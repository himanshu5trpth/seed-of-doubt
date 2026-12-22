"""Static Python AST determinism scanner (never executes user code)."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

from .models import DeterminismAudit, DeterminismFinding, Status


def detect_optional_packages() -> dict[str, str | None]:
    """Detect optional scientific libraries without crashing if absent."""
    found: dict[str, str | None] = {}
    for pkg, mod_name in (("torch", "torch"), ("numpy", "numpy"), ("sklearn", "sklearn")):
        spec = importlib.util.find_spec(mod_name)
        if spec is None:
            found[pkg] = None
        else:
            try:
                mod = __import__(mod_name)
                found[pkg] = str(getattr(mod, "__version__", "installed"))
            except Exception:
                found[pkg] = "installed"
    return found


def _dotted_name(node: ast.AST | None) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _const_value(node: ast.AST | None) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)):
            return -node.operand.value
    return None


def _kw_map(call: ast.Call) -> dict[str, ast.AST]:
    return {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}


def scan_script(script_path: Path) -> DeterminismAudit:
    """Inspect a Python ML/experiment script statically via AST for determinism hazards."""
    path_str = str(script_path)
    if not script_path.is_file():
        return DeterminismAudit(
            script_path=path_str,
            overall_status=Status.UNKNOWN,
            findings=[
                DeterminismFinding(
                    rule_id="DET-00",
                    status=Status.UNKNOWN,
                    title="Target Script Missing",
                    detail=f"File does not exist: {script_path}",
                    recommendation="Provide a valid Python script path via --script.",
                )
            ],
            summary_note="Script not found; static AST scan could not run.",
        )

    try:
        source = script_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=path_str)
    except SyntaxError as err:
        return DeterminismAudit(
            script_path=path_str,
            overall_status=Status.UNKNOWN,
            findings=[
                DeterminismFinding(
                    rule_id="DET-00",
                    status=Status.UNKNOWN,
                    title="Python Syntax Error",
                    line=err.lineno,
                    detail=f"Could not parse AST: {err.msg}",
                    recommendation="Fix syntax errors before running determinism checks.",
                )
            ],
            summary_note="AST parse failed; determinism state is UNKNOWN.",
        )

    lines = source.splitlines()

    def line_snippet(lineno: int | None) -> str:
        if lineno is None or lineno < 1 or lineno > len(lines):
            return ""
        return lines[lineno - 1].strip()[:120]

    imported: set[str] = set()

    def _bind_target(target: ast.AST, bindings: dict[str, str | None]) -> None:
        if isinstance(target, ast.Name):
            bindings[target.id] = None
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _bind_target(elt, bindings)
        elif isinstance(target, ast.Starred):
            _bind_target(target.value, bindings)

    def _collect_scope_bindings(stmts: list[ast.stmt]) -> dict[str, str | None]:
        bindings: dict[str, str | None] = {}

        def walk_block(block: list[ast.stmt]) -> None:
            for stmt in block:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        imported.add(alias.name.split(".")[0])
                        bound_name = alias.asname or alias.name.split(".")[0]
                        bindings[bound_name] = alias.name if alias.asname else bound_name
                elif isinstance(stmt, ast.ImportFrom):
                    if stmt.level == 0 and stmt.module:
                        imported.add(stmt.module.split(".")[0])
                        for alias in stmt.names:
                            if alias.name != "*":
                                bindings[alias.asname or alias.name] = f"{stmt.module}.{alias.name}"
                    else:
                        for alias in stmt.names:
                            if alias.name != "*":
                                bindings[alias.asname or alias.name] = None
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    bindings[stmt.name] = None
                elif isinstance(stmt, ast.Assign):
                    for tgt in stmt.targets:
                        _bind_target(tgt, bindings)
                elif isinstance(stmt, ast.AnnAssign):
                    if stmt.value is not None:
                        _bind_target(stmt.target, bindings)
                elif isinstance(stmt, ast.AugAssign):
                    _bind_target(stmt.target, bindings)
                elif isinstance(stmt, ast.If):
                    walk_block(stmt.body)
                    walk_block(stmt.orelse)
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _bind_target(stmt.target, bindings)
                    walk_block(stmt.body)
                    walk_block(stmt.orelse)
                elif isinstance(stmt, ast.While):
                    walk_block(stmt.body)
                    walk_block(stmt.orelse)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        if item.optional_vars is not None:
                            _bind_target(item.optional_vars, bindings)
                    walk_block(stmt.body)
                elif isinstance(stmt, ast.Try) or type(stmt).__name__ == "TryStar":
                    walk_block(stmt.body)
                    for handler in stmt.handlers:
                        if handler.name:
                            bindings[handler.name] = None
                        walk_block(handler.body)
                    walk_block(stmt.orelse)
                    walk_block(stmt.finalbody)
                elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                    for case in stmt.cases:
                        walk_block(case.body)

        walk_block(stmts)
        return bindings

    scopes: list[tuple[str, dict[str, str | None]]] = [("module", _collect_scope_bindings(tree.body))]

    def _lookup_binding(head: str) -> tuple[bool, str | None]:
        last_idx = len(scopes) - 1
        for idx in range(last_idx, -1, -1):
            kind, frame = scopes[idx]
            if kind == "class" and idx != last_idx:
                continue
            if head in frame:
                return True, frame[head]
        return False, None

    def resolved_name(node: ast.AST) -> tuple[str, bool]:
        name = _dotted_name(node)
        head, _, tail = name.partition(".")
        is_bound, target = _lookup_binding(head)
        if target is not None:
            return (f"{target}.{tail}" if tail else target), True
        return name, is_bound

    seed_args: list[str] = []
    seed_calls: list[str] = []
    metric_emissions: list[str] = []

    has_random_rng_use = False
    has_np_rng_use = False
    has_random_seed_call = False
    has_np_seed_call = False
    has_torch_seed_call = False
    has_torch_cuda_seed_call = False
    uses_cuda = False
    cudnn_benchmark_true: list[tuple[int, str]] = []
    has_torch_deterministic_algo = False
    has_cudnn_deterministic = False
    unseeded_splits: list[tuple[int, str, str]] = []
    unseeded_loaders: list[tuple[int, str]] = []
    has_dataloader_call = False
    lightning_seed_calls = 0
    lightning_worker_issues: list[tuple[int, str, str]] = []
    hardcoded_42_lines: list[tuple[int, str]] = []
    reads_pythonhashseed = False
    uses_set_iter = False

    def _arg_shadow_bindings(args: ast.arguments) -> dict[str, str | None]:
        shadows: dict[str, str | None] = {}
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            shadows[arg.arg] = None
        if args.vararg is not None:
            shadows[args.vararg.arg] = None
        if args.kwarg is not None:
            shadows[args.kwarg.arg] = None
        return shadows

    class _ScannerVisitor(ast.NodeVisitor):
        def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            for dec in node.decorator_list:
                self.visit(dec)
            for default in node.args.defaults:
                self.visit(default)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    self.visit(kw_default)
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if arg.annotation is not None:
                    self.visit(arg.annotation)
            if node.args.vararg and node.args.vararg.annotation is not None:
                self.visit(node.args.vararg.annotation)
            if node.args.kwarg and node.args.kwarg.annotation is not None:
                self.visit(node.args.kwarg.annotation)
            if node.returns is not None:
                self.visit(node.returns)

            frame = _arg_shadow_bindings(node.args)
            frame.update(_collect_scope_bindings(node.body))
            scopes.append(("function", frame))
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                scopes.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._visit_func(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._visit_func(node)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            for dec in node.decorator_list:
                self.visit(dec)
            for base in node.bases:
                self.visit(base)
            for kw in node.keywords:
                self.visit(kw)

            scopes.append(("class", _collect_scope_bindings(node.body)))
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                scopes.pop()

        def visit_Lambda(self, node: ast.Lambda) -> None:
            for default in node.args.defaults:
                self.visit(default)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    self.visit(kw_default)
            scopes.append(("function", _arg_shadow_bindings(node.args)))
            try:
                self.visit(node.body)
            finally:
                scopes.pop()

        def visit_Assign(self, node: ast.Assign) -> None:
            self._check_assignment(node, node.targets)
            self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if node.value is not None:
                self._check_assignment(node, [node.target])
            self.generic_visit(node)

        def _check_assignment(self, node: ast.Assign | ast.AnnAssign, targets: list[ast.expr]) -> None:
            nonlocal has_cudnn_deterministic, reads_pythonhashseed
            for tgt in targets:
                tname = _dotted_name(tgt)
                if tname.endswith("cudnn.benchmark") and _const_value(node.value) is True:
                    cudnn_benchmark_true.append((node.lineno, line_snippet(node.lineno)))
                elif tname.endswith("cudnn.deterministic") and _const_value(node.value) is True:
                    has_cudnn_deterministic = True
                elif isinstance(tgt, ast.Name) and tgt.id.lower() in {"seed", "random_seed", "default_seed"}:
                    if _const_value(node.value) == 42:
                        hardcoded_42_lines.append((node.lineno, line_snippet(node.lineno)))
                elif isinstance(tgt, ast.Subscript):
                    base = _dotted_name(tgt.value)
                    if base in {"os.environ", "environ"} and _const_value(tgt.slice) == "PYTHONHASHSEED":
                        reads_pythonhashseed = True

        def visit_Call(self, node: ast.Call) -> None:
            nonlocal has_random_seed_call, has_np_seed_call, has_torch_seed_call
            nonlocal has_torch_cuda_seed_call, uses_cuda, has_random_rng_use, has_np_rng_use
            nonlocal has_torch_deterministic_algo, has_dataloader_call, lightning_seed_calls
            nonlocal reads_pythonhashseed

            cname = _dotted_name(node.func)
            short = cname.split(".")[-1]
            resolved, is_bound = resolved_name(node.func)
            kws = _kw_map(node)
            is_lightning_seed = resolved in {
                "lightning.pytorch.seed_everything", "lightning.seed_everything",
                "pytorch_lightning.seed_everything",
            } or (cname in {"seed_everything", "pl.seed_everything", "lightning.seed_everything"} and not is_bound)
            is_hf_seed = resolved in {
                "accelerate.utils.set_seed", "accelerate.utils.random.set_seed",
                "transformers.set_seed", "transformers.trainer_utils.set_seed",
            }

            # Argparse seed arguments
            if short == "add_argument":
                arg_flags = [_const_value(a) for a in node.args if isinstance(_const_value(a), str)]
                if any("seed" in f.lower() for f in arg_flags):
                    seed_args.append(", ".join(arg_flags))
                    if "default" in kws and _const_value(kws["default"]) == 42:
                        hardcoded_42_lines.append((node.lineno, line_snippet(node.lineno)))

            # Explicit seed calls
            if cname in {"random.seed"}:
                has_random_seed_call = True
                seed_calls.append(f"{cname}@L{node.lineno}")
            elif cname in {"np.random.seed", "numpy.random.seed", "np.random.default_rng", "numpy.random.default_rng", "Random"} or cname.endswith(".Random"):
                has_np_seed_call = has_np_seed_call or ("np" in cname or "numpy" in cname)
                if cname.endswith("Random") and node.args:
                    has_random_seed_call = True
                seed_calls.append(f"{cname}@L{node.lineno}")
            elif cname in {"torch.manual_seed", "torch.random.manual_seed"}:
                has_torch_seed_call = True
                seed_calls.append(f"{cname}@L{node.lineno}")
            elif cname in {"torch.cuda.manual_seed", "torch.cuda.manual_seed_all"}:
                has_torch_cuda_seed_call = True
                uses_cuda = True
                seed_calls.append(f"{cname}@L{node.lineno}")
            elif is_hf_seed or is_lightning_seed:
                has_random_seed_call = True
                has_np_seed_call = True
                has_torch_seed_call = True
                has_torch_cuda_seed_call = True
                seed_calls.append(f"{cname}@L{node.lineno}")
                if is_lightning_seed:
                    lightning_seed_calls += 1
                    workers = kws.get("workers")
                    if workers is None and len(node.args) >= 2:
                        workers = node.args[1]
                    if not isinstance(workers, ast.Constant) or workers.value is not True:
                        if workers is None:
                            reason = "workers=True is omitted"
                        elif not isinstance(workers, ast.Constant):
                            reason = "workers is a non-literal expression (expected workers=True)"
                        else:
                            reason = "workers is not literal True"
                        lightning_worker_issues.append((node.lineno, line_snippet(node.lineno), reason))
            elif cname == "tf.random.set_seed":
                has_random_seed_call = True
                has_np_seed_call = True
                has_torch_seed_call = True
                seed_calls.append(f"{cname}@L{node.lineno}")

            # RNG usage
            if cname.startswith("random.") and cname != "random.seed":
                has_random_rng_use = True
            if (cname.startswith("np.random.") or cname.startswith("numpy.random.")) and "seed" not in short and "default_rng" not in short:
                has_np_rng_use = True

            # PyTorch determinism
            if cname == "torch.use_deterministic_algorithms" and node.args and _const_value(node.args[0]) is True:
                has_torch_deterministic_algo = True
            if cname == "torch.backends.cudnn.deterministic" or "cuda" in cname:
                if "cuda" in cname:
                    uses_cuda = True

            # Data splitting & shuffling
            if short == "train_test_split":
                rs = kws.get("random_state")
                if rs is None or _const_value(rs) is None and isinstance(rs, ast.Constant):
                    unseeded_splits.append((node.lineno, short, line_snippet(node.lineno)))
                elif rs is None:
                    unseeded_splits.append((node.lineno, short, line_snippet(node.lineno)))
            elif short in {"KFold", "StratifiedKFold", "ShuffleSplit", "StratifiedShuffleSplit"}:
                shuf = kws.get("shuffle")
                rs = kws.get("random_state")
                if shuf is not None and _const_value(shuf) is True:
                    if rs is None or (isinstance(rs, ast.Constant) and rs.value is None):
                        unseeded_splits.append((node.lineno, short, line_snippet(node.lineno)))
            elif resolved == "torch.utils.data.DataLoader" or (cname == "DataLoader" and not is_bound):
                has_dataloader_call = True
                shuf = kws.get("shuffle")
                gen = kws.get("generator")
                if shuf is not None and _const_value(shuf) is True and gen is None:
                    unseeded_loaders.append((node.lineno, line_snippet(node.lineno)))

            # PYTHONHASHSEED env reads
            if cname in {"os.environ.get", "os.getenv"} and node.args and _const_value(node.args[0]) == "PYTHONHASHSEED":
                reads_pythonhashseed = True

            # Metric output detection
            if cname in {"json.dump", "json.dumps"}:
                metric_emissions.append(f"{cname}@L{node.lineno}")
            elif short == "print":
                txt = line_snippet(node.lineno).lower()
                if any(tok in txt for tok in ("acc", "loss", "f1", "auc", "rmse", "mae", "score", "metric")):
                    metric_emissions.append(f"print@L{node.lineno}")

            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            nonlocal uses_cuda
            dname = _dotted_name(node)
            if ".cuda" in dname or dname.endswith(".cuda"):
                uses_cuda = True
            self.generic_visit(node)

        def visit_For(self, node: ast.For) -> None:
            nonlocal uses_set_iter
            if isinstance(node.iter, ast.Call) and _dotted_name(node.iter.func) == "set":
                uses_set_iter = True
            self.generic_visit(node)

    _ScannerVisitor().visit(tree)

    if "PYTHONHASHSEED" in source:
        reads_pythonhashseed = True

    findings: list[DeterminismFinding] = []

    # DET-01: CLI seed parameter
    if seed_args:
        findings.append(
            DeterminismFinding(
                rule_id="DET-01",
                status=Status.PASS,
                title="Parameterized Seed Flag",
                detail=f"Found CLI seed flag(s): {', '.join(seed_args)}.",
            )
        )
    else:
        findings.append(
            DeterminismFinding(
                rule_id="DET-01",
                status=Status.WARNING,
                title="Missing CLI Seed Parameter",
                detail="No argparse '--seed' option found; multi-seed runner may be unable to vary seeds via CLI flags.",
                recommendation="Expose '--seed' via argparse and route it into all RNGs and splitters.",
            )
        )

    # DET-02: Python / NumPy RNG seeding
    if (has_random_rng_use and not has_random_seed_call) or (has_np_rng_use and not has_np_seed_call):
        missing = []
        if has_random_rng_use and not has_random_seed_call:
            missing.append("random.seed(seed)")
        if has_np_rng_use and not has_np_seed_call:
            missing.append("np.random.seed(seed) or np.random.default_rng(seed)")
        findings.append(
            DeterminismFinding(
                rule_id="DET-02",
                status=Status.FAIL,
                title="Unseeded Python / NumPy RNG",
                detail=f"RNG calls detected without matching seeding: {', '.join(missing)}.",
                recommendation="Seed both Python's random module and NumPy's Generator with the trial seed.",
            )
        )
    elif has_random_seed_call or has_np_seed_call:
        findings.append(
            DeterminismFinding(
                rule_id="DET-02",
                status=Status.PASS,
                title="Python / NumPy RNG Seeded",
                detail=f"Detected RNG seed calls: {', '.join(seed_calls)}.",
            )
        )
    else:
        findings.append(
            DeterminismFinding(
                rule_id="DET-02",
                status=Status.NOT_RUN,
                title="Python / NumPy RNG Usage",
                detail="No direct random or numpy.random calls detected in script AST.",
            )
        )

    # DET-03: PyTorch seeding
    if "torch" in imported:
        if not has_torch_seed_call:
            findings.append(
                DeterminismFinding(
                    rule_id="DET-03",
                    status=Status.FAIL,
                    title="PyTorch Imported Without torch.manual_seed",
                    detail="Script imports torch but never calls torch.manual_seed(...) or seed_everything(...).",
                    recommendation="Call torch.manual_seed(seed) and torch.cuda.manual_seed_all(seed) before model init.",
                )
            )
        elif uses_cuda and not has_torch_cuda_seed_call:
            findings.append(
                DeterminismFinding(
                    rule_id="DET-03",
                    status=Status.WARNING,
                    title="CUDA Used Without manual_seed_all",
                    detail="CUDA calls detected alongside torch.manual_seed, but torch.cuda.manual_seed_all was not found.",
                    recommendation="Add torch.cuda.manual_seed_all(seed) for multi-GPU/CUDA determinism.",
                )
            )
        else:
            findings.append(
                DeterminismFinding(
                    rule_id="DET-03",
                    status=Status.PASS,
                    title="PyTorch Seeded",
                    detail="Detected PyTorch-compatible seed call.",
                )
            )
    else:
        findings.append(
            DeterminismFinding(
                rule_id="DET-03",
                status=Status.NOT_RUN,
                title="PyTorch Seeding",
                detail="PyTorch is not imported in this script.",
            )
        )

    # DET-04: Unseeded data splits & DataLoaders
    if unseeded_splits:
        first_ln, fn_name, snip = unseeded_splits[0]
        findings.append(
            DeterminismFinding(
                rule_id="DET-04",
                status=Status.FAIL,
                title="Unseeded Data Split or Fold Shuffler",
                line=first_ln,
                snippet=snip,
                detail=f"Found {len(unseeded_splits)} unseeded splitter call(s) ({fn_name} without fixed random_state).",
                recommendation="Pass a fixed random_state (separate from model seed for fixed-split comparisons) to train_test_split / KFold.",
            )
        )
    elif has_dataloader_call and lightning_worker_issues:
        first_ln, snip, reason = lightning_worker_issues[0]
        findings.append(
            DeterminismFinding(
                rule_id="DET-04",
                status=Status.WARNING,
                title="Lightning DataLoader Workers Not Seeded",
                line=first_ln,
                snippet=snip,
                detail=f"Found {len(lightning_worker_issues)} seed_everything call(s) without literal workers=True while DataLoader is used; {reason}.",
                recommendation="Pass workers=True to every Lightning seed_everything call when using DataLoader.",
            )
        )
    elif unseeded_loaders and not lightning_seed_calls:
        first_ln, snip = unseeded_loaders[0]
        findings.append(
            DeterminismFinding(
                rule_id="DET-04",
                status=Status.WARNING,
                title="DataLoader(shuffle=True) Without Explicit Generator",
                line=first_ln,
                snippet=snip,
                detail=f"Found {len(unseeded_loaders)} DataLoader(shuffle=True) call(s) relying on global RNG instead of torch.Generator().manual_seed(seed).",
                recommendation="Pass generator=torch.Generator().manual_seed(seed) to DataLoader.",
            )
        )
    else:
        findings.append(
            DeterminismFinding(
                rule_id="DET-04",
                status=Status.PASS,
                title="Data Split & Loader Determinism",
                detail="No unseeded train_test_split, shuffled KFold, or unguarded DataLoader(shuffle=True) calls found.",
            )
        )

    # DET-05: Nondeterministic PyTorch / cuDNN settings
    if "torch" in imported:
        if cudnn_benchmark_true:
            ln, snip = cudnn_benchmark_true[0]
            findings.append(
                DeterminismFinding(
                    rule_id="DET-05",
                    status=Status.FAIL,
                    title="cudnn.benchmark = True Enabled",
                    line=ln,
                    snippet=snip,
                    detail="cuDNN autotuning picks non-deterministic kernels across runs.",
                    recommendation="Set torch.backends.cudnn.benchmark = False and torch.use_deterministic_algorithms(True).",
                )
            )
        elif has_torch_deterministic_algo or has_cudnn_deterministic:
            findings.append(
                DeterminismFinding(
                    rule_id="DET-05",
                    status=Status.PASS,
                    title="PyTorch Deterministic Algorithms Configured",
                    detail="Script enables deterministic PyTorch/cuDNN behavior.",
                )
            )
        else:
            findings.append(
                DeterminismFinding(
                    rule_id="DET-05",
                    status=Status.WARNING,
                    title="PyTorch Deterministic Mode Not Explicit",
                    detail="torch.use_deterministic_algorithms(True) was not detected.",
                    recommendation="Enable torch.use_deterministic_algorithms(True) when comparing tight seed margins.",
                )
            )
    else:
        findings.append(
            DeterminismFinding(
                rule_id="DET-05",
                status=Status.NOT_RUN,
                title="PyTorch Deterministic Backend Flags",
                detail="PyTorch is not imported in this script.",
            )
        )

    # DET-06: PYTHONHASHSEED awareness
    if reads_pythonhashseed:
        findings.append(
            DeterminismFinding(
                rule_id="DET-06",
                status=Status.PASS,
                title="PYTHONHASHSEED Referenced",
                detail="Script checks or references PYTHONHASHSEED; seedcheck runner also pins PYTHONHASHSEED=<seed> per subprocess.",
            )
        )
    elif uses_set_iter:
        findings.append(
            DeterminismFinding(
                rule_id="DET-06",
                status=Status.WARNING,
                title="Set Iteration Without PYTHONHASHSEED Guard",
                detail="Script iterates directly over set(...) without setting PYTHONHASHSEED; seedcheck pins PYTHONHASHSEED automatically during runs.",
                recommendation="Sort set items before iterating or run under seedcheck so PYTHONHASHSEED is pinned.",
            )
        )
    else:
        findings.append(
            DeterminismFinding(
                rule_id="DET-06",
                status=Status.PASS,
                title="Hash Seed Control",
                detail="No unguarded set-iteration hazard detected; seedcheck pins PYTHONHASHSEED=<seed> per subprocess.",
            )
        )

    # DET-07: Metric emission
    if metric_emissions:
        findings.append(
            DeterminismFinding(
                rule_id="DET-07",
                status=Status.PASS,
                title="Machine-Readable Metric Output Detected",
                detail=f"Found metric emission pattern(s): {', '.join(metric_emissions[:4])}.",
            )
        )
    else:
        findings.append(
            DeterminismFinding(
                rule_id="DET-07",
                status=Status.WARNING,
                title="No Clear Metric Output Detected",
                detail="No json.dump(s) or metric print statement found in AST.",
                recommendation="Write structured JSON metrics to {out_json} or print 'metric=value' so seedcheck never reports MISSING_METRIC.",
            )
        )

    # DET-08: Hardcoded seed=42 notice
    if hardcoded_42_lines:
        ln, snip = hardcoded_42_lines[0]
        status_42 = Status.WARNING if not seed_args else Status.PASS
        detail_42 = (
            f"Hardcoded seed=42 default at line {ln}. "
            + ("CLI '--seed' allows overriding, but keep multi-seed pre-registration active." if seed_args else "No CLI override detected: one lucky seed=42 is not a result.")
        )
        findings.append(
            DeterminismFinding(
                rule_id="DET-08",
                status=status_42,
                title="Seed=42 Default Footprint",
                line=ln,
                snippet=snip,
                detail=detail_42,
                recommendation="Pre-register at least 5 diverse seeds (e.g. 42, 101, 202, 303, 404) before running candidate comparisons.",
            )
        )
    else:
        findings.append(
            DeterminismFinding(
                rule_id="DET-08",
                status=Status.PASS,
                title="No Hardcoded Seed=42 Lock-In",
                detail="No hardcoded seed=42 constant or default detected.",
            )
        )

    statuses = {f.status for f in findings}
    if Status.FAIL in statuses:
        overall = Status.FAIL
    elif Status.WARNING in statuses:
        overall = Status.WARNING
    elif Status.PASS in statuses:
        overall = Status.PASS
    else:
        overall = Status.UNKNOWN

    frameworks = sorted(pkg for pkg in ("torch", "numpy", "sklearn") if pkg in imported)
    fail_cnt = sum(1 for f in findings if f.status == Status.FAIL)
    warn_cnt = sum(1 for f in findings if f.status == Status.WARNING)
    note = f"Static AST scan complete: {fail_cnt} failure(s), {warn_cnt} warning(s). User code was not executed or modified."

    return DeterminismAudit(
        script_path=path_str,
        overall_status=overall,
        detected_seed_args=seed_args,
        detected_seed_calls=seed_calls,
        detected_frameworks=frameworks,
        metric_emissions=metric_emissions,
        findings=findings,
        summary_note=note,
    )
