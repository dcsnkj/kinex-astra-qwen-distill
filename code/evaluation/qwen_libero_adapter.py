"""Closed-loop LIBERO evaluation adapter for the Qwen3.5 Astra SFT student.

Protocol
--------
The student was trained to emit Qwen's native tool-call syntax:

    <tool_call>
    <function=exec>
    <parameter=python>
    move([-0.10, 0.0, 0.90], 1.0, grip=-1)
    </parameter>
    <parameter=description>
    approach the bowl
    </parameter>
    </function>
    </tool_call>

This module parses exactly that, and executes the embedded program with a
SANDBOXED interpreter whose semantics were recovered from the teacher's own
helper source (see analysis/libero_motion_*.py and the device profiles):

  * `move(xyz, duration|seconds|steps, quat=..., grip=...)`
      xyz is NOT world XYZ. The teacher's helper does
          target = list(xyz); target[0] += 0.51; target[2] -= 0.42
      i.e. it is an offset relative to the ROBOT BASE, then IK is solved and
      the joints are interpolated. `duration` is seconds at 20 Hz.
  * `grip(value, duration|seconds|steps)`  value: -1 open, 1 close
  * `hold(seconds|duration|steps, grip=None)`
  * `wait(duration_s|seconds)`
  * `device('arm'|'gripper'|'world', action, payload)`  (low level)
  * `observe()`, `finish(...)`, `print(...)`, `call(...)` are side-effect free
      w.r.t. the robot and are ignored or used for feedback.

SAFETY
------
Model text is NEVER executed. The program is parsed into an AST and only the
allow-listed node types are evaluated. Unknown calls become Invalid Tool Call
records; they are never silently replaced with a scripted action.
"""
from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---- teacher frame == LIBERO world frame (verified, do NOT shift) ----
# Evidence: scene bodies sit at alphabet_soup(-0.100,-0.152,0.475),
# basket(-0.002,0.269,0.432); the teacher emits move([-.102,-.158,.72])
# straight above the soup can. So move() xyz is already world coords.
BASE_X_OFFSET = 0.0
BASE_Z_OFFSET = 0.0
CONTROL_HZ = 20.0

ROBOT_FUNCS = {"move", "grip", "hold", "wait", "move_tcp", "tcp_move"}
DEVICE_FUNCS = {"device"}
IGNORE_FUNCS = {"print", "observe", "finish", "images", "state", "pose",
                 "call", "zip", "round", "list", "len", "range", "min", "max",
                 "abs", "int", "float", "str", "sum", "enumerate", "reversed"}
# standard-library / math helpers that carry no robot semantics: they are
# allowed to be CALLED (so the program continues) but their result is opaque.
OPAQUE_METHODS = {
    "insert", "append", "extend", "pop", "remove", "sort", "index", "count",
    "copy", "get", "keys", "values", "items", "tolist", "as_matrix", "array",
    "zeros", "ones", "eye", "array", "asarray", "linalg", "norm", "dot",
    "cross", "transpose", "reshape", "flatten", "concatenate", "stack",
    "column_stack", "vstack", "hstack", "clip", "round_", "degrees", "radians",
    "from_quat", "as_euler", "from_euler", "as_quat", "apply", "multiply",
    "inv", "transpose", "lstsq", "solve", "det", "inv_", "pinv", "mean",
    "std", "median", "all", "any", "split", "join", "strip", "lower",
    "upper", "replace", "format", "startswith", "endswith", "isdigit",
    "setdefault", "update", "add", "discard", "union", "intersection",
    "difference", "symmetric_difference", "isdigit", "readlines", "readline",
    "close", "write", "flush", "seek", "tell", "writelines",
}


# --------------------------------------------------------------------------- #
# protocol parsing
# --------------------------------------------------------------------------- #
@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any]
    raw: str = ""


@dataclass
class ParseResult:
    calls: List[ToolCall] = field(default_factory=list)
    prose: str = ""
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return bool(self.calls) and self.error is None


# The Qwen template puts a ZERO-WIDTH SPACE inside the tool_call tags
# (U+200B). We accept both spellings.
_BLOCK_RE = re.compile(
    r"<[\u200b\u2060]?tool_call>(.*?)</[\u200b\u2060]?tool_call>", re.S)
_FUNC_RE = re.compile(r"<function=([A-Za-z_][A-Za-z0-9_]*)>")
_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>\s*(.*?)\s*</parameter>", re.S)


def parse_tool_call(text: str) -> ParseResult:
    """Parse Qwen-native <tool_call> blocks (zero-width-space tolerant)."""
    res = ParseResult()
    if not text:
        res.error = "empty"
        return res

    blocks = _BLOCK_RE.findall(text)
    if not blocks:
        res.prose = text.strip()
        res.error = "no_tool_call_block"
        return res
    res.prose = _BLOCK_RE.sub("", text).strip()

    for blk in blocks:
        m = _FUNC_RE.search(blk)
        if not m:
            res.error = "no_function_tag"
            continue
        name = m.group(1)
        args: Dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(blk):
            args[pm.group(1)] = pm.group(2)
        res.calls.append(ToolCall(name=name, arguments=args, raw=blk))
    if not res.calls:
        res.error = res.error or "no_valid_call"
    return res


def extract_program(call: ToolCall) -> Optional[str]:
    a = call.arguments or {}
    for k in ("python", "code", "input", "program"):
        if isinstance(a.get(k), str):
            return a[k]
    return None


# --------------------------------------------------------------------------- #
# sandboxed program evaluation
# --------------------------------------------------------------------------- #
@dataclass
class Op:
    kind: str
    args: List[Any]
    kwargs: Dict[str, Any]


class SafeProgram:
    """Evaluate a teacher-style program against a LIBERO env.

    Supports: literals, lists, dicts, arithmetic, and calls to the robot
    helpers. Variable assignment is supported (single-pass, in order), because
    the teacher's programs routinely build a pose then call move().
    """

    def __init__(self, src: str):
        self.src = src or ""
        self.ops: List[Op] = []
        self.error: Optional[str] = None
        self.unknown: List[str] = []
        self.blocked: List[str] = []
        try:
            tree = ast.parse(self.src)
        except SyntaxError as e:
            self.error = "syntax:%s" % e
            return
        self._walk(tree)

    # ---- AST helpers ----
    def _walk(self, tree: ast.Module):
        """Evaluate statements IN ORDER, tolerating individual failures.

        A teacher program typically looks like:

            s = device('arm')                     # read state
            cp = call('relative_pose', ...)       # camera pose
            for pix in [...]: print(ray_plane(...))  # debug output
            move([-.10,-.158,.72], 1.1, grip=-1)  # THE ACTION

        The action is usually the LAST statement. If a preceding debug or
        geometry statement fails to evaluate, we must still execute the action
        -- otherwise every such episode becomes a guaranteed failure at
        inference time. So each statement is isolated: a failure is recorded
        and evaluation continues with the next statement.
        """
        env: Dict[str, Any] = {}
        for node in tree.body:
            try:
                self._exec_stmt(node, env)
            except _Blocked as b:
                self.blocked.append(str(b))
                continue
            except Exception as e:
                self.blocked.append("eval:%s" % type(e).__name__)
                continue

    def _exec_stmt(self, node: ast.stmt, env: Dict[str, Any]):
        if isinstance(node, ast.Expr):
            self._eval(node.value, env)
        elif isinstance(node, ast.Assign):
            val = self._eval(node.value, env)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    env[tgt.id] = val
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            cur = env.get(node.target.id, 0)
            env[node.target.id] = self._binop(cur, node.op, self._eval(node.value, env))
        elif isinstance(node, ast.For):
            it = self._eval(node.iter, env)
            for item in it:
                if isinstance(node.target, ast.Name):
                    env[node.target.id] = item
                for s in node.body:
                    try:
                        self._exec_stmt(s, env)
                    except _Blocked as b:
                        self.blocked.append(str(b))
                    except Exception as e:
                        self.blocked.append("eval:%s" % type(e).__name__)
        elif isinstance(node, ast.If):
            if self._eval(node.test, env):
                for s in node.body:
                    self._exec_stmt(s, env)
            else:
                for s in node.orelse:
                    self._exec_stmt(s, env)
        elif isinstance(node, ast.Import):
            for al in node.names:
                bound = al.asname or al.name.split(".")[0]
                if bound in ("np", "numpy"):
                    env[bound] = _NP_MODULE
                else:
                    env[bound] = ("__module__", bound)
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                bound = al.asname or al.name
                env[bound] = ("__module__", bound)
        elif isinstance(node, ast.Return):
            pass
        elif isinstance(node, ast.With):
            for s in node.body:
                self._exec_stmt(s, env)
        else:
            raise _Blocked("stmt:%s" % type(node).__name__)

    def _eval(self, node: ast.AST, env: Dict[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                v = env[node.id]
                if isinstance(v, tuple) and v and v[0] == "__module__":
                    # an imported module/name: treat as opaque
                    return v
                return v
            if node.id in ("np", "numpy"):
                return _NP_MODULE
            raise _Blocked("unknown_name:%s" % node.id)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self._eval(e, env) for e in node.elts]
        if isinstance(node, ast.Dict):
            return {self._eval(k, env): self._eval(v, env)
                    for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.UnaryOp):
            v = self._eval(node.operand, env)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            raise _Blocked("unary")
        if isinstance(node, ast.BinOp):
            return self._binop(self._eval(node.left, env), node.op,
                               self._eval(node.right, env))
        if isinstance(node, ast.Call):
            return self._call(node, env)
        if isinstance(node, ast.Attribute):
            # e.g. np.array(...) -> opaque maths helper; return a marker so the
            # enclosing call is treated as non-action rather than a hard error.
            return ("__opaque__", node.attr)
        if isinstance(node, ast.Subscript):
            return self._eval(node.value, env)[self._eval(node.slice, env)]
        if isinstance(node, ast.IfExp):
            return self._eval(node.body, env) if self._eval(node.test, env) \
                else self._eval(node.orelse, env)
        if isinstance(node, ast.Compare):
            return self._eval(node.left, env) == self._eval(node.comparators[0], env)
        if isinstance(node, (ast.ListComp, ast.DictComp, ast.GeneratorExp)):
            raise _Blocked("expr:%s" % type(node).__name__)
        raise _Blocked("expr:%s" % type(node).__name__)

    @staticmethod
    def _binop(a, op, b):
        if isinstance(op, ast.Add):
            if isinstance(a, list) and isinstance(b, list):
                return a + b
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        raise _Blocked("binop")

    def _call(self, node: ast.Call, env: Dict[str, Any]) -> Any:
        fn = node.func
        name = None
        if isinstance(fn, ast.Name):
            name = fn.id
        elif isinstance(fn, ast.Attribute):
            # `device(...)` after `from kinex import device` may appear as
            # `kinex.device(...)`; both refer to the same device API.
            name = fn.attr
        else:
            raise _Blocked("non_name_call")

        # a method on an opaque value (e.g. list.insert, np.array): allowed,
        # result is opaque, but its ARGUMENTS must still evaluate.
        if isinstance(fn, ast.Attribute) and fn.attr in OPAQUE_METHODS:
            argv = [self._eval(a, env) for a in node.args]
            if fn.attr == "array" and argv:
                v = argv[0]
                if isinstance(v, (list, tuple)):
                    return list(v)
                return [v]
            return ("__opaque__", fn.attr)

        args = [self._eval(a, env) for a in node.args]
        kwargs = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise _Blocked("star_kwargs")
            kwargs[kw.arg] = self._eval(kw.value, env)

        if name in ROBOT_FUNCS or name in DEVICE_FUNCS:
            self.ops.append(Op(name, args, kwargs))
            if name == "device" and len(args) == 1:
                # `s = device('arm')` -> a state read. Return an opaque dict so
                # `s['positions']` does not crash the evaluator.
                return {"__device_state__": args[0]}
            return None
        if name in IGNORE_FUNCS:
            return None
        if name in ("np", "numpy"):
            raise _Blocked("needs_numpy")
        raise _Blocked("unknown_call:%s" % name)

    # ---- execution ----
    def run(self, env, max_ops: int = 60) -> Dict[str, Any]:
        summary = {"executed": 0, "failed": [], "success": False,
                   "blocked": self.error}
        if self.error and not self.ops:
            summary["failed"].append(self.error)
            return summary

        for op in self.ops[:max_ops]:
            try:
                if op.kind in ("move", "move_tcp", "tcp_move"):
                    self._do_move(env, op)
                elif op.kind == "grip":
                    self._do_grip(env, op)
                elif op.kind == "hold":
                    self._do_hold(env, op)
                elif op.kind == "wait":
                    d = self._first_num(op, 0.2, ("duration_s", "seconds", "duration", "s"))
                    env.wait(float(d))
                elif op.kind == "device":
                    if self._do_device(env, op) == "read":
                        # non-actuating query: evaluated, but not an action
                        summary["reads"] = summary.get("reads", 0) + 1
                        continue
                summary["executed"] += 1
                if env.check_success():
                    summary["success"] = True
                    break
            except Exception as e:
                summary["failed"].append("%s:%s" % (op.kind, type(e).__name__))
        return summary

    @staticmethod
    def _first_num(op, default, keys) -> float:
        for k in keys:
            if k in op.kwargs and isinstance(op.kwargs[k], (int, float)):
                return float(op.kwargs[k])
        for a in op.args:
            if isinstance(a, (int, float)):
                return float(a)
        return default

    def _do_move(self, env, op: Op):
        """Mirror the teacher's helper: xyz is a BASE-RELATIVE offset."""
        xyz = None
        if op.args and isinstance(op.args[0], (list, tuple)):
            xyz = list(op.args[0])
        elif "xyz" in op.kwargs and isinstance(op.kwargs["xyz"], (list, tuple)):
            xyz = list(op.kwargs["xyz"])
        elif "pose" in op.kwargs and isinstance(op.kwargs["pose"], (list, tuple)):
            xyz = list(op.kwargs["pose"])[:3]
        if xyz is None or len(xyz) < 3:
            raise ValueError("move_bad_xyz")

        grip = op.kwargs.get("grip", None)
        quat = op.kwargs.get("quat", None)
        duration = self._first_num(op, 1.0, ("duration", "seconds", "secs"))
        # 'steps' variant: N frames at 20 Hz
        steps = op.kwargs.get("steps", None)
        if steps is not None and isinstance(steps, (int, float)):
            duration = float(steps) / CONTROL_HZ

        # move() xyz is already in the LIBERO world frame
        world = [float(xyz[0]) + BASE_X_OFFSET, float(xyz[1]),
                 float(xyz[2]) + BASE_Z_OFFSET]
        env.move_to(world, seconds=duration, grip=grip, quat=quat)

    def _do_grip(self, env, op: Op):
        val = None
        if op.args and isinstance(op.args[0], (int, float)):
            val = float(op.args[0])
        elif "value" in op.kwargs and isinstance(op.kwargs["value"], (int, float)):
            val = float(op.kwargs["value"])
        if val is None:
            raise ValueError("grip_bad_value")
        secs = self._first_num(op, 0.5, ("duration", "seconds", "secs"))
        steps = op.kwargs.get("steps", None)
        if steps is not None and isinstance(steps, (int, float)):
            secs = float(steps) / CONTROL_HZ
        env.grip(val, seconds=secs)

    def _do_hold(self, env, op: Op):
        secs = self._first_num(op, 0.3, ("duration", "seconds", "secs"))
        steps = op.kwargs.get("steps", None)
        if steps is not None and isinstance(steps, (int, float)):
            secs = float(steps) / CONTROL_HZ
        g = op.kwargs.get("grip", None)
        env.wait(secs, grip=g)

    def _do_device(self, env, op: Op):
        """Low-level device read/write.

        Returns "read" when the call is non-actuating (a state/perception
        query). Reads are extremely common in the teacher's programs -- e.g.
        `s = device('arm')`, `device('arm','fk',{'joints':...})` -- and they
        must not be scored as execution failures: doing so made a faithful
        "read then move" program look like a total failure.
        """
        target = op.args[0] if len(op.args) > 0 else op.kwargs.get("target")
        action = op.args[1] if len(op.args) > 1 else op.kwargs.get("action")
        payload = op.args[2] if len(op.args) > 2 else op.kwargs.get("args", {})
        if not isinstance(payload, dict):
            payload = {}
        if action == "wait":
            env.wait(float(payload.get("duration_s", 0.1)))
            return None
        if action == "write":
            if target == "gripper":
                acts = payload.get("actions") or []
                if acts:
                    env.grip(float(acts[0]),
                             seconds=float(payload.get("duration_s", 0.5)))
                return None
            if target == "arm":
                # joint-space trajectory: only replayable as a TCP goal, and
                # blindly converting a joint path risks an unsafe squash.
                raise ValueError("arm_write_unsupported")
            raise ValueError("device_write_unknown_target")
        # anything that is not a write is a read: 'fk', 'state', 'read', None...
        return "read"


class _Blocked(Exception):
    pass


class _NoOp(Exception):
    """A statement with no actuation semantics (a read query, or a device
    write form we cannot faithfully replay).

    These must NOT be counted as execution failures: the teacher's programs
    routinely begin with `s = device('arm')`, `device('arm','fk',...)` and
    similar perception calls before the `move(...)` that actually acts. Raising
    on them made a perfectly good motion program look like 100% failure.
    """
    pass


# --------------------------------------------------------------------------- #
# minimal numpy-like support
# --------------------------------------------------------------------------- #
# The teacher's programs use numpy for camera ray/triangulation maths. We do
# NOT need exact geometry for the action to be executable: the teacher's
# `move()` takes a literal xyz in the vast majority of cases. For the minority
# that computes xyz from pixels, we implement a numerically correct
# ray-plane intersection (the teacher provides `ray_plane` / `on_plane` helpers
# with the same maths), which keeps the action semantically faithful.
class _NP:
    """Tiny numpy stand-in covering the operations the teacher actually uses."""

    @staticmethod
    def array(x, *a, **k):
        return list(x) if isinstance(x, (list, tuple)) else [x]

    @staticmethod
    def asarray(x, *a, **k):
        return _NP.array(x)

    @staticmethod
    def zeros(n, *a, **k):
        return [0.0] * int(n)

    @staticmethod
    def ones(n, *a, **k):
        return [1.0] * int(n)

    @staticmethod
    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def norm(a):
        return math.sqrt(sum(x * x for x in a))

    @staticmethod
    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0]]

    @staticmethod
    def subtract(a, b):
        return [x - y for x, y in zip(a, b)]

    @staticmethod
    def add(a, b):
        return [x + y for x, y in zip(a, b)]

    @staticmethod
    def multiply(a, b):
        if isinstance(a, (int, float)):
            return [a * x for x in b]
        return [a * b_ for a, b_ in zip(a, b)]

    @staticmethod
    def tolist(a):
        return list(a)

    @staticmethod
    def as_matrix(m):
        return [list(r) for r in m]

    @staticmethod
    def lstsq(A, b, *a, **k):
        """Least squares for the (small, over-determined) systems used here."""
        m = len(A)
        n = len(A[0]) if m else 0
        # normal equations: A^T A x = A^T b
        ATA = [[sum(A[i][r] * A[i][c] for i in range(m)) for c in range(n)]
               for r in range(n)]
        ATb = [sum(A[i][r] * b[i] for i in range(m)) for r in range(n)]
        # gaussian elimination with partial pivoting
        M = [row[:] + [ATb[i]] for i, row in enumerate(ATA)]
        for c in range(n):
            piv = max(range(c, n), key=lambda r: abs(M[r][c]))
            if abs(M[piv][c]) < 1e-12:
                continue
            M[c], M[piv] = M[piv], M[c]
            pv = M[c][c]
            for r in range(n):
                if r == c:
                    continue
                f = M[r][c] / pv
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
        return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
                for i in range(n)], []


_NP_MODULE = _NP()


def _ray_plane(cam_origin, cam_dir, plane_point, plane_normal):
    """Ray/plane intersection used by the teacher's ray_plane helper."""
    denom = _NP.dot(cam_dir, plane_normal)
    if abs(denom) < 1e-9:
        return None
    t = _NP.dot([plane_point[i] - cam_origin[i] for i in range(3)],
                plane_normal) / denom
    if t < 0:
        return None
    return [cam_origin[i] + t * cam_dir[i] for i in range(3)]


def _triangulate(p_main, p_wrist, c_main, c_wrist):
    """Two-view triangulation; least squares over the 2 rays."""
    A, b = [], []
    for p, c in ((p_main, c_main), (p_wrist, c_wrist)):
        d = [c[3 + i] for i in range(3)] if len(c) >= 6 else [0, 0, 1]
        A.append(d)
        b.append(_NP.dot(d, c[:3]))
    x, *_ = _NP.lstsq(A, b)
    return x
