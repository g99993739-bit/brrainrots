#!/usr/bin/env python3
"""Inventory manager: reads a CSV of SKUs and prints a Markdown stock review.

Output: Action Required -> Executive Summary -> Reorder Table ->
Strategic Recommendations -> Assumptions.

CSV columns (header names, case-insensitive; only sku + current_stock required):
  sku, name, current_stock,
  avg_daily_sales  OR  sold_last_30_days,
  lead_time_days, moq, safety_stock,
  unit_cost, order_cost, holding_cost_pct   (all three needed for true EOQ)
  seasonal_factor                            (e.g. 1.5 = expect 50% more demand)

Usage:
  python3 inventory_manager.py sample_inventory.csv
  python3 inventory_manager.py data.csv --critical 5 --low 10 --overstock 90 --out report.md
"""
import argparse, csv, math, sys

ICON = {"CRITICAL": "🔴 CRITICAL", "LOW": "🟡 LOW", "HEALTHY": "🟢 HEALTHY",
        "OVERSTOCK": "🔵 OVERSTOCK", "DEAD": "⚫ DEAD STOCK", "NO DATA": "⚪ NO DATA"}
ORDER = ["CRITICAL", "LOW", "NO DATA", "DEAD", "OVERSTOCK", "HEALTHY"]


def num(row, *keys):
    for k in keys:
        v = (row.get(k) or "").strip().replace(",", "").replace("$", "").replace("%", "")
        if v:
            return float(v)
    return None


def analyze(row, o, assumptions):
    sku = row.get("sku", "").strip()
    item = {"sku": sku, "name": (row.get("name") or row.get("item_name") or "").strip()}
    stock = num(row, "current_stock", "stock", "on_hand")
    if stock is None:
        assumptions.append(f"{sku}: no current stock given, skipped")
        return None
    item["stock"] = stock

    avg = num(row, "avg_daily_sales", "daily_sales")
    if avg is None:
        sold = num(row, "sold_last_30_days", "sold_30d")
        avg = sold / 30 if sold is not None else None
    if avg is None:
        item.update(status="NO DATA", days=None, qty=0, rop=None)
        assumptions.append(f"{sku}: no sales data; cannot compute days left (please provide)")
        return item
    season = num(row, "seasonal_factor") or 1.0
    avg *= season
    item["avg"] = avg

    lead = num(row, "lead_time_days", "lead_time")
    if lead is None:
        lead = o.default_lead
        assumptions.append(f"{sku}: lead time missing, assumed {lead:g} days")
    moq = num(row, "moq") or 1
    safety = num(row, "safety_stock")
    if safety is None:
        safety = math.ceil(avg * o.safety_days)
        if avg > 0:
            assumptions.append(f"{sku}: safety stock assumed {o.safety_days:g} days = {safety:g} units")

    rop = avg * lead + safety
    item.update(rop=rop, lead=lead, moq=moq)

    if avg == 0:
        item.update(days=None, status="DEAD" if stock > 0 else "HEALTHY", qty=0)
        return item

    days = stock / avg
    days_to_rop = (stock - rop) / avg
    item["days"] = days
    if days < o.critical:
        status = "CRITICAL"
    elif days > o.overstock:
        status = "OVERSTOCK"
    elif days_to_rop <= o.low:
        status = "LOW"
    else:
        status = "HEALTHY"
    item["status"] = status

    qty, basis = 0, ""
    if status in ("CRITICAL", "LOW"):
        uc, oc, hp = num(row, "unit_cost"), num(row, "order_cost"), num(row, "holding_cost_pct")
        if uc and oc and hp:
            qty = math.sqrt(2 * avg * 365 * oc / (uc * hp / 100))
            basis = "EOQ"
        else:
            qty = avg * (lead + o.cover_days) + safety - stock
            basis = f"cover {o.cover_days:g}d"
        qty = max(qty, rop - stock, moq)          # never order below ROP gap or MOQ
        qty = math.ceil(qty / moq) * moq           # round up to MOQ multiples
        if qty == moq and basis:
            basis += ", MOQ"
    item.update(qty=int(qty), basis=basis)
    if season != 1.0:
        assumptions.append(f"{sku}: demand scaled by seasonal factor {season:g}")
    return item


def fmt(n, d=0):
    return "—" if n is None else f"{n:,.{d}f}"


def report(items, assumptions, o):
    items.sort(key=lambda i: (ORDER.index(i["status"]), i.get("days") or 1e9))
    by = {s: [i for i in items if i["status"] == s] for s in ORDER}
    label = lambda i: f"{i['sku']}" + (f" ({i['name']})" if i["name"] else "")
    out = []

    # Action Required
    acts = [f"**Place PO for {label(i)} today:** {i['qty']:,} units ({fmt(i['days'],1)} days left)"
            for i in by["CRITICAL"]]
    for i in by["LOW"]:
        gap = (i["stock"] - i["rop"]) / i["avg"]
        when = "now (already below reorder point)" if gap <= 0 else f"within {gap:.0f} days"
        acts.append(f"Place PO for {label(i)} {when}: {i['qty']:,} units")
    acts += [f"Get sales data for {label(i)}" for i in by["NO DATA"]]
    out.append("## ⚡ Action Required")
    out += [f"- {a}" for a in acts] or ["- None. All SKUs are above their reorder points."]

    # Executive Summary
    out.append("\n## Executive Summary")
    out.append(f"- **{len(by['CRITICAL'])} critical, {len(by['LOW'])} low** out of {len(items)} SKUs"
               + (f"; most urgent: {label(by['CRITICAL'][0])} with {fmt(by['CRITICAL'][0]['days'],1)} days left"
                  if by["CRITICAL"] else ""))
    tied = by["OVERSTOCK"] + by["DEAD"]
    if tied:
        units = sum(i["stock"] for i in tied)
        out.append(f"- **{len(tied)} overstock/dead SKUs** holding {units:,.0f} units: "
                   + ", ".join(i["sku"] for i in tied))
    else:
        out.append("- No overstock or dead stock.")
    if by["NO DATA"] or assumptions:
        out.append(f"- {len(assumptions)} assumption(s) made due to missing data (see bottom)")

    # Reorder table
    out.append("\n## Reorder Table")
    out.append("| SKU / Item | Current Stock | Days Left | Reorder Point | Status | Recommended Order Qty |")
    out.append("|---|---:|---:|---:|---|---:|")
    for i in items:
        q = f"**{i['qty']:,}** ({i['basis']})" if i.get("qty") else "—"
        days = "∞" if i["status"] == "DEAD" else fmt(i.get("days"), 1)
        out.append(f"| {label(i)} | {fmt(i['stock'])} | {days} | {fmt(i.get('rop'))} | {ICON[i['status']]} | {q} |")

    # Strategy
    out.append("\n## Strategic Recommendations")
    recs = []
    for i in by["DEAD"]:
        recs.append(f"**{label(i)}** has no sales: liquidate, return to supplier, or bundle with a best-seller.")
    for i in by["OVERSTOCK"]:
        excess = i["stock"] - i["avg"] * o.overstock
        recs.append(f"**{label(i)}** has {i['days']:.0f} days of stock (~{excess:,.0f} units over the {o.overstock:g}-day cap): "
                    "run a promotion or bundle it, and pause reorders.")
    long_lead = [i for i in by["CRITICAL"] + by["LOW"] if i.get("lead", 0) >= 21]
    if long_lead:
        recs.append("Long lead times on " + ", ".join(i["sku"] for i in long_lead)
                    + ": raise safety stock or find a backup supplier.")
    big_moq = [i for i in items if i.get("avg") and i.get("moq", 1) > i["avg"] * 60]
    if big_moq:
        recs.append("MOQ is more than 60 days of demand for " + ", ".join(i["sku"] for i in big_moq)
                    + ": negotiate a lower MOQ or combine orders.")
    if by["CRITICAL"]:
        recs.append("Critical items suggest safety stock is too low; review it after this cycle.")
    out += [f"- {r}" for r in recs] or ["- Stock levels are balanced; no changes recommended."]

    if assumptions:
        out.append("\n## Assumptions")
        out += [f"- {a}" for a in assumptions]
    return "\n".join(out) + "\n"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("csv", nargs="?", help="inventory CSV (reads stdin if omitted)")
    a.add_argument("--critical", type=float, default=5, help="days left below which status is CRITICAL")
    a.add_argument("--low", type=float, default=10, help="days until reorder point for LOW status")
    a.add_argument("--overstock", type=float, default=90, help="days left above which status is OVERSTOCK")
    a.add_argument("--safety-days", type=float, default=7, help="default safety stock in days of sales")
    a.add_argument("--cover-days", type=float, default=30, help="days of demand to order beyond lead time (no EOQ data)")
    a.add_argument("--default-lead", type=float, default=14, help="lead time assumed when missing")
    a.add_argument("--out", help="also write report to this file")
    o = a.parse_args()

    f = open(o.csv, newline="", encoding="utf-8-sig") if o.csv else sys.stdin
    reader = csv.DictReader(f)
    reader.fieldnames = [h.strip().lower().replace(" ", "_") for h in reader.fieldnames]
    assumptions, items = [], []
    for row in reader:
        it = analyze(row, o, assumptions)
        if it:
            items.append(it)
    text = report(items, assumptions, o)
    print(text)
    if o.out:
        with open(o.out, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
