# -*- coding: utf-8 -*-
"""Static lexical-scope undefined-name checker for Python 3.9+ (stdlib ast only).

Catches misspelled / leftover local variable names without executing code. Handles function/lambda
parameters, closures, comprehension target scopes, global/nonlocal declarations, class scopes,
imports, and exception target bindings.

Usage: python audit/lint_names.py src/*.py (or default all files under src/)
"""
import ast
import builtins
import sys
from pathlib import Path

BUILTINS = set(dir(builtins))
# Python module dunder names always defined at module scope
BUILTINS.update({"__name__", "__file__", "__doc__", "__package__", "__loader__", "__spec__", "__path__", "__cached__"})


class Scope:
    def __init__(self, parent=None, kind="func"):
        self.parent = parent
        self.kind = kind  # 'module', 'func', 'comp', 'class'
        self.names = set()
        self.globals = set()

    def is_defined(self, name):
        s = self
        while s is not None:
            if name in s.globals:
                return True
            if name in s.names:
                # class scope names are NOT visible inside nested functions (methods)
                if s.kind == "class":
                    # Only visible when reference comes directly inside class body, tracked via direct scope check
                    if s is self:
                        return True
                else:
                    return True
            if s.kind == "module":
                return name in s.names
            s = s.parent
        return False


class Checker(ast.NodeVisitor):
    def __init__(self):
        self.module_scope = Scope(None, "module")
        self.scope = self.module_scope
        self.problems = []

    def push(self, kind="func"):
        self.scope = Scope(self.scope, kind)

    def pop(self):
        self.scope = self.scope.parent

    def bind_args(self, args):
        for a in args.posonlyargs + args.args + args.kwonlyargs:
            self.scope.names.add(a.arg)
        if args.vararg:
            self.scope.names.add(args.vararg.arg)
        if args.kwarg:
            self.scope.names.add(args.kwarg.arg)

    def report(self, node):
        self.problems.append((getattr(node, "lineno", -1), node.id))

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self.scope.names.add(node.id)
        elif isinstance(node.ctx, ast.Load):
            if not self.scope.is_defined(node.id) and node.id not in BUILTINS:
                self.report(node)

    def visit_Global(self, node):
        for n in node.names:
            self.module_scope.names.add(n)
            self.scope.globals.add(n)

    def visit_Nonlocal(self, node):
        for n in node.names:
            s = self.scope.parent
            while s is not None and s.kind not in ("func", "module"):
                s = s.parent
            if s is not None:
                s.names.add(n)

    def visit_Import(self, node):
        for a in node.names:
            self.scope.names.add(a.asname or a.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for a in node.names:
            if a.name != "*":
                self.scope.names.add(a.asname or a.name)

    def visit_ExceptHandler(self, node):
        if node.name:
            self.scope.names.add(node.name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self.scope.names.add(node.name)
        for d in node.decorator_list:
            self.visit(d)
        for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
            self.visit(d)
        self.push("func")
        self.bind_args(node.args)
        # collect all names assigned anywhere in this function's own block beforehand so forward references inside branches work
        pre = _collect_stores(node.body)
        self.scope.names.update(pre)
        for stmt in node.body:
            self.visit(stmt)
        self.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
            self.visit(d)
        self.push("func")
        self.bind_args(node.args)
        self.visit(node.body)
        self.pop()

    def visit_ClassDef(self, node):
        self.scope.names.add(node.name)
        for b in list(node.bases) + [k.value for k in node.keywords]:
            self.visit(b)
        for d in node.decorator_list:
            self.visit(d)
        self.push("class")
        for stmt in node.body:
            self.visit(stmt)
        self.pop()

    def _comp(self, node, val_nodes):
        # First iterable evaluated in enclosing scope
        if node.generators:
            self.visit(node.generators[0].iter)
            self.push("comp")
            self.visit_target_names(node.generators[0].target)
            for cond in node.generators[0].ifs:
                self.visit(cond)
            for gen in node.generators[1:]:
                self.visit(gen.iter)
                self.visit_target_names(gen.target)
                for cond in gen.ifs:
                    self.visit(cond)
            for vn in val_nodes:
                self.visit(vn)
            self.pop()

    def visit_target_names(self, target):
        self.visit(target)

    def visit_ListComp(self, node):
        self._comp(node, [node.elt])

    def visit_SetComp(self, node):
        self._comp(node, [node.elt])

    def visit_GeneratorExp(self, node):
        self._comp(node, [node.elt])

    def visit_DictComp(self, node):
        self._comp(node, [node.key, node.value])


def _collect_stores(stmts):
    out = set()

    class CV(ast.NodeVisitor):
        def visit_Name(self, node):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                out.add(node.id)

        def visit_FunctionDef(self, node):
            out.add(node.name)  # bind def name in enclosing scope; do not descend into body

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Lambda(self, node):
            pass

        def visit_ClassDef(self, node):
            out.add(node.name)

        def visit_Import(self, node):
            for a in node.names:
                out.add((a.asname or a.name).split(".")[0])

        def visit_ImportFrom(self, node):
            for a in node.names:
                if a.name != "*":
                    out.add(a.asname or a.name)

        def visit_ExceptHandler(self, node):
            if node.name:
                out.add(node.name)
            self.generic_visit(node)

        def visit_ListComp(self, node):
            self.visit(node.elt)  # comprehension target names are local to comp; only outer expressions bind outer vars

        def visit_SetComp(self, node):
            self.visit(node.elt)

        def visit_GeneratorExp(self, node):
            self.visit(node.elt)

        def visit_DictComp(self, node):
            self.visit(node.key)
            self.visit(node.value)

    cv = CV()
    for s in stmts:
        cv.visit(s)
    return out


def check_file(path):
    src = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    # pre-populate module scope with all module-level bindings before checking so functions can call later-defined globals
    chk = Checker()
    chk.module_scope.names.update(_collect_stores(tree.body))
    for stmt in tree.body:
        chk.visit(stmt)
    # dedup & ignore duplicate reports on same name+line
    seen = set()
    uniq = []
    for ln, nm in sorted(chk.problems):
        if (nm, ln) not in seen:
            seen.add((nm, ln))
            uniq.append((ln, nm))
    return uniq


def main():
    paths = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else sorted(Path("src").glob("*.py"))
    bad = 0
    for p in paths:
        issues = check_file(p)
        if issues:
            bad += 1
            print("FAIL %s:" % p)
            for ln, nm in issues:
                print("   line %d: undefined name '%s'" % (ln, nm))
        else:
            print("OK   %s" % p)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
