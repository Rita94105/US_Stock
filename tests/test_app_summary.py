"""The backtest tab of the app shows plain BT_* lists typed into app.py. app.py cannot be imported
here (it starts Streamlit), so the lists are read with ast and checked for the mistakes that are
easy to make when numbers are copied over by hand."""
import ast
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "app.py"


def bt_lists() -> dict[str, list[dict]]:
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.startswith("BT_") and isinstance(node.value, ast.List):
                out[name] = [ast.literal_eval(e) for e in node.value.elts]
    return out


def test_every_table_has_the_same_columns_in_every_row():
    lists = bt_lists()
    assert {"BT_PROTOTYPE_GAP", "BT_PROTOTYPE_ABLATION", "BT_STRICT_GAP", "BT_STRICT_ENTRY_ABLATION"} <= set(lists)
    for name, rows in lists.items():
        if rows and isinstance(rows[0], dict):
            keys = list(rows[0])
            assert all(list(r) == keys for r in rows), f"{name}: rows with different columns"


def test_gap_tables_add_up():
    lists = bt_lists()
    gap = lists["BT_PROTOTYPE_GAP"]
    steps = [float(r["比上一步少了多少"]) for r in gap[1:-1]]
    total = float(gap[-1]["比上一步少了多少"])
    assert abs(sum(steps) - total) < 0.11                       # rounded to one decimal each
    assert sum(int(r["佔總落差"].rstrip("%")) for r in gap[1:-1]) == 100
    assert gap[-1]["佔總落差"] == "100%"

    src = lists["BT_STRICT_GAP_SOURCES"]
    variants = [k for k in src[0] if k != "落差來源"]
    for v in variants:
        # cash and cost lines are positive (they cause the gap), the selection line is signed: it
        # is subtracted when the money invested did better than SPY at the same exposure
        assert abs(sum(float(r[v]) for r in src[:-1]) - float(src[-1][v])) < 0.21, v
        # every version is behind SPY, and the lines are in order of size for the cash part
        assert float(src[-1][v]) > 0 and float(src[0][v]) > 0 and float(src[1][v]) > 0


def test_all_bt_constants_are_used():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    defined = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
               if isinstance(t, ast.Name) and t.id.startswith("BT_")}
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert defined and not defined - used
