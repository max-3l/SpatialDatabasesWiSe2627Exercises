from __future__ import annotations

import html
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from IPython.display import HTML, display


def all_nodes(rtree: RTree) -> list[Node]:
    """
    Return a list of all nodes in the R-tree.
    """
    nodes = []
    stack = [rtree.root]
    while stack:
        node = stack.pop()
        nodes.append(node)
        if not node.is_leaf():
            stack.extend(node.children)
    return nodes

def check_parent_correctness(rtree: RTree) -> bool:
    """
    Check that all nodes except the root have a parent node and the parent is correct.
    """
    for node in all_nodes(rtree):
        if node is not rtree.root and (node.parent is None or node not in node.parent.children):
            return False
    return True

def check_mbr_correctness(node: Node) -> bool:
    """
    Check that the MBR of the node is the union of its children's MBRs.
    """
    expected_mbr = None
    for child in node.children:
        if child.mbr is None:
            continue
        expected_mbr = child.mbr if expected_mbr is None else expected_mbr.enlarge_with(child.mbr)
    return node.mbr == expected_mbr

def check_fill_correctness(node: Node, min_children: int, max_children: int) -> bool:
    """
    Check that the node has at least `min_children` and at most `max_children` children.
    """
    if node.parent is not None:  # Skip root node
        num_children = len(node.children)
        return min_children <= num_children <= max_children
    return True

def check_level_correctness(node: Node) -> bool:
    """
    Check that all children of the node are nodes exactly one level below it.
    """
    if not node.is_leaf():
        return all(hasattr(child, "children") and child.level == node.level - 1 for child in node.children)
    return True

def check_root_correctness(rtree: RTree) -> bool:
    """
    Check that the root node has at least two children (unless it's a leaf).
    """
    root = rtree.root
    if not root.is_leaf():
        num_children = len(root.children)
        return num_children >= 2
    return True

def check_rtree_invariants(rtree: RTree) -> tuple[bool, bool, bool, bool]:
    """
    Check the invariants of the R-Tree to ensure its correctness.

    Invariants checked:
    1. All nodes except the root have a parent node.
    2. Each node's MBR be the union of its children's MBRs.
    3. Each node (except the root) has at least `min_children` and at most `max_children` children.
    4. All children of a node are nodes exactly one `level` below it.
    5. The root node has at least two children (unless it's a leaf).

    Returns a list of booleans indicating whether each invariant holds.
    """

    invariants = []

    # Check parent correctness for all nodes
    parent_correct = check_parent_correctness(rtree)
    invariants.append(parent_correct)

    # Check MBR correctness for all nodes
    mbr_correct = all(check_mbr_correctness(node) for node in all_nodes(rtree))
    invariants.append(mbr_correct)

    # Check fill correctness for all nodes
    fill_correct = all(check_fill_correctness(node, rtree.node_capacity // 2, rtree.node_capacity) for node in all_nodes(rtree))
    invariants.append(fill_correct)

    # Check level correctness for all nodes
    level_correct = all(check_level_correctness(node) for node in all_nodes(rtree))
    invariants.append(level_correct)

    # Check root correctness
    root_correct = check_root_correctness(rtree)
    invariants.append(root_correct)

    return invariants


INVARIANT_NAMES = ["Parents", "MBRs", "Fill", "Levels", "Root"]  # same order as check_rtree_invariants


@dataclass
class Test:
    """
    One row of the result table.

    description: short text of the test case, wrapped in the table if too long.
    run: builds and returns the R-tree under test (e.g. inserts some points).
    correct: given that R-tree, tells whether the operation did what it should (e.g. all points are found).
    """
    description: str
    run: Callable[[], RTree]
    correct: Callable[[RTree], bool]
    number: int = 0  # assigned by run_all_tests, used by debug_test


def _mark(ok: bool) -> str:
    return "✅" if ok else "❌"


def run_tests(tests: list[Test]) -> None:
    """
    Run all tests and show a table: test | correctness | one column per R-tree invariant.
    If a test raises, all of its cells are ❌ and the error is shown when hovering over the description.
    """
    rows = []
    for test in tests:
        error = ""
        try:
            rtree = test.run()
            cells = [bool(test.correct(rtree)), *check_rtree_invariants(rtree)]
        except Exception as exc:
            cells = [False] * (1 + len(INVARIANT_NAMES))
            error = f"{type(exc).__name__}: {exc}"
        title = f' title="{html.escape(error)}"' if error else ""
        cols = "".join(f"<td>{_mark(ok)}</td>" for ok in cells)
        rows.append(f'<tr><td>{test.number or ""}</td><td class="test"{title}>{html.escape(test.description)}</td>{cols}</tr>')

    header = "".join(f"<th>{name}</th>" for name in ["#", "Test", "Correctness", *INVARIANT_NAMES])
    display(HTML(
        "<style>.rtree-tests td.test {white-space: normal; max-width: 22em; text-align: left;}"
        ".rtree-tests td, .rtree-tests th {text-align: center;}</style>"
        f'<table class="rtree-tests"><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
    ))


def _random_points(Point, n: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    return [Point(f"p{i}", rng.uniform(0, 100, size=2)) for i in range(n)]


def _contains_exactly(rtree: RTree, expected: list) -> bool:
    """The tree stores exactly the `expected` objects (compared by identity, each exactly once)."""
    stored = list(rtree.root.all_points())
    return sorted(map(id, stored)) == sorted(map(id, expected))


def _insert_tests(RTree, Point, rtree_insert, capacity: int = 4) -> list[Test]:
    def build(n: int, seed: int = 0):
        points = _random_points(Point, n, seed)
        rtree = RTree(node_capacity=capacity)
        for point in points:
            rtree_insert(rtree, point)
        return rtree, points

    def case(description: str, n: int, seed: int = 0) -> Test:
        built = {}

        def run():
            built["rtree"], built["points"] = build(n, seed)
            return built["rtree"]

        return Test(description, run, lambda rtree: _contains_exactly(rtree, built["points"]))

    return [
        case("Insert one point into an empty tree", 1),
        case(f"Insert {capacity} points: the root leaf is full but must not split", capacity),
        case(f"Insert {capacity + 1} points: the root leaf overflows, is split and a new root is created", capacity + 1),
        case(f"Insert {capacity ** 2 + 1} points: a second level of nodes overflows and splits", capacity ** 2 + 1),
        case("Insert 50 random points (tree of height 3 or more)", 50, seed=1),
        case("Insert 200 random points", 200, seed=2),
    ]


def _delete_tests(RTree, Point, rtree_insert, delete, capacity: int = 4) -> list[Test]:
    def case(description: str, n: int, to_delete: Callable[[list], list], seed: int = 0) -> Test:
        built = {}

        def run():
            points = _random_points(Point, n, seed)
            rtree = RTree(node_capacity=capacity)
            for point in points:
                rtree_insert(rtree, point)
            removed = to_delete(points)
            for point in removed:
                delete(rtree, point)
            built["remaining"] = [point for point in points if point not in removed]
            return rtree

        return Test(description, run, lambda rtree: _contains_exactly(rtree, built["remaining"]))

    def missing_object() -> Test:
        built = {}

        def run():
            points = _random_points(Point, 10)
            rtree = RTree(node_capacity=capacity)
            for point in points:
                rtree_insert(rtree, point)
            built["points"] = points
            try:
                delete(rtree, Point("not-in-tree", [-1.0, -1.0]))
                built["raised"] = False
            except ValueError:
                built["raised"] = True
            return rtree

        return Test("Delete an object that is not in the tree: raises ValueError and leaves the tree unchanged", run,
                    lambda rtree: built["raised"] and _contains_exactly(rtree, built["points"]))

    return [
        case("Delete the only point: the tree is empty afterwards", 1, lambda points: points),
        case("Delete one point of a full leaf: no underflow", capacity, lambda points: points[:1]),
        case("Delete one point so that a leaf underflows and its children are reinserted", 12, lambda points: points[:1]),
        case("Delete half of 30 random points", 30, lambda points: points[::2], seed=1),
        case("Delete all of 30 random points: the tree is empty afterwards", 30, lambda points: points, seed=2),
        missing_object(),
    ]


_TESTS: dict[int, Test] = {}


def _tree_text(node, indent: int = 0) -> list[str]:
    pad = "  " * indent
    if hasattr(node, "children"):
        mbr = "None" if node.mbr is None else f"{node.mbr.min_coordinates.round(1).tolist()}..{node.mbr.max_coordinates.round(1).tolist()}"
        lines = [f"{pad}Node(level={node.level}, {len(node.children)} children, mbr={mbr})"]
        for child in node.children:
            lines += _tree_text(child, indent + 1)
        return lines
    return [f"{pad}{getattr(node, 'name', node)} {getattr(node, 'coordinates', '')}"]


def _failed_invariants(rtree: RTree) -> list[str]:
    """Human-readable list of the nodes that violate an invariant."""
    problems = []
    for i, node in enumerate(all_nodes(rtree)):
        label = f"Node(level={node.level}, {len(node.children)} children)"
        if node is not rtree.root and (node.parent is None or node not in node.parent.children):
            problems.append(f"Parents: {label} has a wrong or missing parent")
        if not check_mbr_correctness(node):
            problems.append(f"MBRs: {label} has an MBR that is not the union of its children's MBRs")
        if not check_fill_correctness(node, rtree.node_capacity // 2, rtree.node_capacity):
            problems.append(f"Fill: {label} must have {rtree.node_capacity // 2}..{rtree.node_capacity} children")
        if not check_level_correctness(node):
            problems.append(f"Levels: {label} has children that are not exactly one level below it")
    if not check_root_correctness(rtree):
        problems.append("Root: an inner root needs at least 2 children")
    return problems


def debug_test(number: int):
    test = _TESTS[number]
    print(f"Test {number}: {test.description}\n")
    rtree = test.run()  # not caught on purpose: the traceback points at the failing line
    print(f"Correct (tree holds exactly the expected objects): {_mark(bool(test.correct(rtree)))}")
    problems = _failed_invariants(rtree)
    print("Invariants: " + ("✅ all hold" if not problems else "❌ violated"))
    for problem in problems:
        print(f"  ❌ {problem}")
    print("\nTree:")
    print("\n".join(_tree_text(rtree.root)))
    return rtree


def run_all_tests(RTree, Point, rtree_insert, delete) -> None:
    _TESTS.clear()
    for title, tests in [
        ("Insertion", _insert_tests(RTree, Point, rtree_insert)),
        ("Deletion", _delete_tests(RTree, Point, rtree_insert, delete)),
    ]:
        for test in tests:
            test.number = len(_TESTS) + 1
            _TESTS[test.number] = test
        display(HTML(f"<h4>{title}</h4>"))
        run_tests(tests)
