#!/usr/bin/env python
"""cua22 local web app: small deterministic sites for web tasks.

Runs inside the OSWorld VM with the guest's own Python (Flask is already installed there
for the OSWorld guest server):   python cua22web.py /home/user/.cua22web/site.json
Every state change is written atomically to cfg["state_path"] (JSON); task checkers read
that file with OSWorld's vm_file getter + check_json metric.

The state logic (initial_state / apply) is pure and import-safe without Flask, so the task
generator uses the very same code to compute oracle and near-miss end states offline.
"""
from __future__ import annotations

import copy
import html
import json
import os
import sys
from typing import Any, Dict, List, Tuple
from urllib.parse import quote

Form = Dict[str, List[str]]


def _f(form: Form, k: str, default: str = "") -> str:
    v = form.get(k)
    return (v[0] if v else default).strip()


def _int(s: str, default: int = 0) -> int:
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return default


# =============================================================================== state

def initial_state(cfg: Dict[str, Any]) -> Dict[str, Any]:
    s = cfg["site"]
    d = cfg.get("data", {})
    st: Dict[str, Any] = {"site": s, "events": 0}
    if s in ("contact", "survey", "booking", "verify"):
        st.update({"submissions": [], "last": None})
    elif s == "wizard":
        st.update({"draft": {}, "accounts": [], "last": None})
    elif s == "shop":
        st.update({"cart": {}, "orders": [], "last_order": None})
    elif s == "crm":
        st.update({"records": {r["id"]: dict(r) for r in d["records"]}})
    elif s == "todo":
        st.update({"items": [dict(x) for x in d["items"]], "next_id": max([x["id"] for x in d["items"]] + [0]) + 1})
        st["summary"] = todo_summary(st)
    elif s == "settings":
        st.update({"settings": dict(d["settings"])})
    elif s == "blog":
        st.update({"reading_list": []})
    elif s == "login":
        st.update({"user": None, "profiles": {u["username"]: {k: v for k, v in u.items() if k != "password"}
                                              for u in d["users"]}, "failed_logins": 0})
    elif s == "static":
        pass
    return st


def todo_by_id(st, i):
    for x in st["items"]:
        if x["id"] == i:
            return x
    return None


def apply(cfg: Dict[str, Any], st: Dict[str, Any], path: str, form: Form) -> Tuple[Dict[str, Any], str]:
    """Apply a POST. Returns (new_state, redirect_location)."""
    st, loc = _apply(cfg, st, path, form)
    if cfg["site"] == "todo":
        st["summary"] = todo_summary(st)
    return st, loc


def todo_summary(st: Dict[str, Any]) -> Dict[str, Any]:
    return {x["title"]: {"priority": x["priority"], "done": x["done"]} for x in st["items"]}


def _apply(cfg: Dict[str, Any], st: Dict[str, Any], path: str, form: Form) -> Tuple[Dict[str, Any], str]:
    st = copy.deepcopy(st)
    s = cfg["site"]
    d = cfg.get("data", {})
    st["events"] += 1
    if s == "contact" and path == "/submit":
        rec = {f["name"]: (form.get(f["name"], []) if f["type"] == "checkboxes" else
                           (_f(form, f["name"]) == "yes" if f["type"] == "checkbox" else _f(form, f["name"])))
               for f in d["fields"]}
        st["submissions"].append(rec)
        st["last"] = rec
        return st, "/thanks"
    if s == "survey" and path == "/submit":
        rec = {}
        for q in d["questions"]:
            if q["type"] == "multi":
                rec[q["id"]] = sorted(form.get(q["id"], []))
            elif q["type"] == "scale":
                rec[q["id"]] = _int(_f(form, q["id"]), None)
            else:
                rec[q["id"]] = _f(form, q["id"])
        st["submissions"].append(rec)
        st["last"] = rec
        return st, "/thanks"
    if s == "booking" and path == "/book":
        rec = {"date": _f(form, "date"), "time": _f(form, "time"), "party": _int(_f(form, "party")),
               "name": _f(form, "name"), "notes": _f(form, "notes")}
        full = d.get("full", {}).get(rec["date"], [])
        if rec["time"] in full or not rec["time"]:
            return st, "/?error=slot"
        st["submissions"].append(rec)
        st["last"] = rec
        return st, "/thanks"
    if s == "verify" and path == "/verify":
        rec = {k: _f(form, k) for k in d["verify_fields"]}
        st["submissions"].append(rec)
        st["last"] = rec
        return st, "/thanks"
    if s == "wizard":
        if path in ("/step/1", "/step/2"):
            for k in form:
                st["draft"][k] = _f(form, k)
            return st, "/step/2" if path == "/step/1" else "/step/3"
        if path == "/step/3":
            for k in form:
                st["draft"][k] = _f(form, k)
            st["draft"]["newsletter"] = _f(form, "newsletter") == "yes"
            acct = dict(st["draft"])
            st["accounts"].append(acct)
            st["last"] = acct
            st["draft"] = {}
            return st, "/done"
    if s == "shop":
        if path == "/cart/add":
            sku, q = _f(form, "sku"), _int(_f(form, "qty", "1"), 1)
            if sku in {p["sku"] for p in d["products"]} and q > 0:
                st["cart"][sku] = st["cart"].get(sku, 0) + q
            return st, "/cart"
        if path == "/cart/update":
            sku, q = _f(form, "sku"), _int(_f(form, "qty", "0"), 0)
            if q <= 0:
                st["cart"].pop(sku, None)
            elif sku in st["cart"]:
                st["cart"][sku] = q
            return st, "/cart"
        if path == "/checkout":
            if not st["cart"]:
                return st, "/cart"
            prices = {p["sku"]: p["price"] for p in d["products"]}
            order = {"number": 1001 + len(st["orders"]), "items": dict(st["cart"]), "n_items": len(st["cart"]),
                     "name": _f(form, "name"), "address": _f(form, "address"), "shipping": _f(form, "shipping"),
                     "total": round(sum(prices[k] * v for k, v in st["cart"].items()), 2)}
            st["orders"].append(order)
            st["last_order"] = order
            st["cart"] = {}
            return st, f"/order/{order['number']}"
    if s == "crm" and path.startswith("/customer/"):
        cid = path.rsplit("/", 1)[-1]
        if cid in st["records"]:
            r = st["records"][cid]
            for k in ("name", "email", "phone", "city", "tier"):
                if k in form:
                    r[k] = _f(form, k)
            r["active"] = _f(form, "active") == "yes"
        return st, f"/customer/{cid}?saved=1"
    if s == "todo":
        if path == "/add":
            title = _f(form, "title")
            if title:
                st["items"].append({"id": st["next_id"], "title": title, "priority": _f(form, "priority", "Normal"),
                                    "done": False})
                st["next_id"] += 1
            return st, "/"
        if path.startswith("/toggle/"):
            x = todo_by_id(st, _int(path.rsplit("/", 1)[-1], -1))
            if x:
                x["done"] = not x["done"]
            return st, "/"
        if path.startswith("/delete/"):
            i = _int(path.rsplit("/", 1)[-1], -1)
            st["items"] = [x for x in st["items"] if x["id"] != i]
            return st, "/"
    if s == "settings" and path == "/settings":
        new = dict(st["settings"])
        for k, spec in d["schema"].items():
            if spec["type"] == "checkbox":
                new[k] = _f(form, k) == "yes"
            elif k in form:
                new[k] = _int(_f(form, k)) if spec.get("int") else _f(form, k)
        st["settings"] = new
        return st, "/settings?saved=1"
    if s == "blog" and path.startswith("/save/"):
        slug = path.rsplit("/", 1)[-1]
        if slug in {p["slug"] for p in d["posts"]} and slug not in st["reading_list"]:
            st["reading_list"].append(slug)
        return st, "/reading-list"
    if s == "blog" and path.startswith("/unsave/"):
        slug = path.rsplit("/", 1)[-1]
        st["reading_list"] = [x for x in st["reading_list"] if x != slug]
        return st, "/reading-list"
    if s == "login":
        if path == "/login":
            u, pw = _f(form, "username"), _f(form, "password")
            ok = any(x["username"] == u and x["password"] == pw for x in d["users"])
            if ok:
                st["user"] = u
                return st, "/profile"
            st["failed_logins"] += 1
            return st, "/login?error=1"
        if path == "/logout":
            st["user"] = None
            return st, "/login"
        if path == "/profile" and st["user"]:
            prof = st["profiles"][st["user"]]
            for k in ("display_name", "email", "timezone"):
                if k in form:
                    prof[k] = _f(form, k)
            return st, "/profile?saved=1"
    st["events"] -= 1
    return st, "/"


# =============================================================================== html

CSS = """
body{font-family:'DejaVu Sans',Arial,sans-serif;margin:0;background:#f4f5f7;color:#222}
header{background:%(c)s;color:#fff;padding:14px 28px;font-size:20px;font-weight:bold}
header a{color:#fff;margin-left:22px;font-size:15px;font-weight:normal;text-decoration:none}
main{max-width:980px;margin:24px auto;background:#fff;padding:24px 32px;border-radius:6px;box-shadow:0 1px 3px #0002}
label{display:block;margin:12px 0 4px;font-weight:bold}
input[type=text],input[type=email],input[type=password],input[type=number],select,textarea{width:340px;padding:7px;border:1px solid #bbb;border-radius:4px;font-size:15px}
textarea{width:520px;height:90px}
.opt{display:inline-block;margin-right:18px;font-weight:normal}
button,.btn{background:%(c)s;color:#fff;border:0;padding:9px 18px;border-radius:4px;font-size:15px;cursor:pointer;text-decoration:none;display:inline-block;margin-top:14px}
table{border-collapse:collapse;width:100%%;margin-top:10px}
td,th{border:1px solid #ddd;padding:7px 9px;text-align:left}th{background:#eef}
.grid{display:flex;flex-wrap:wrap;gap:14px}.card{border:1px solid #ddd;border-radius:6px;padding:12px;width:205px}
.muted{color:#777;font-size:13px}.ok{background:#e6f6e6;padding:8px;border-radius:4px}.err{background:#fde;padding:8px}
nav.side a{display:block;margin:4px 0}
"""


def page(cfg, title: str, body: str) -> str:
    links = "".join(f'<a href="{h}">{html.escape(t)}</a>' for t, h in cfg.get("nav", []))
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)} - "
            f"{html.escape(cfg.get('title', 'Site'))}</title><style>{CSS % {'c': cfg.get('color', '#2b5797')}}</style>"
            f"</head><body><header>{html.escape(cfg.get('title', 'Site'))}{links}</header><main>{body}</main></body></html>")


E = html.escape


def field_html(f: Dict[str, Any], first: bool = False) -> str:
    n, lab, t = f["name"], f["label"], f["type"]
    af = " autofocus" if first else ""
    if t in ("text", "email", "number", "password"):
        return f'<label for="{n}">{E(lab)}</label><input type="{t}" id="{n}" name="{n}"{af}>'
    if t == "textarea":
        return f'<label for="{n}">{E(lab)}</label><textarea id="{n}" name="{n}"{af}></textarea>'
    if t == "select":
        opts = "".join(f"<option>{E(o)}</option>" for o in [""] + f["options"])
        return f'<label for="{n}">{E(lab)}</label><select id="{n}" name="{n}"{af}>{opts}</select>'
    if t == "radio":
        opts = "".join(f'<label class="opt"><input type="radio" name="{n}" value="{E(o)}"> {E(o)}</label>' for o in f["options"])
        return f"<label>{E(lab)}</label>{opts}"
    if t == "checkbox":
        return f'<label class="opt"><input type="checkbox" name="{n}" value="yes"> {E(lab)}</label>'
    if t == "checkboxes":
        opts = "".join(f'<label class="opt"><input type="checkbox" name="{n}" value="{E(o)}"> {E(o)}</label>' for o in f["options"])
        return f"<label>{E(lab)}</label>{opts}"
    raise ValueError(t)


def render(cfg: Dict[str, Any], st: Dict[str, Any], path: str, q: Dict[str, str]) -> Tuple[int, str]:
    s = cfg["site"]
    d = cfg.get("data", {})
    T = lambda title, body: (200, page(cfg, title, body))
    if path == "/thanks":
        return T("Thank you", "<h2>Thank you!</h2><p class='ok'>Your submission was received.</p><a class='btn' href='/'>Back</a>")
    if s == "contact" and path == "/":
        fs = "".join(field_html(f, i == 0) for i, f in enumerate(d["fields"]))
        return T(d.get("heading", "Contact"), f"<h2>{E(d.get('heading', 'Contact us'))}</h2><p>{E(d.get('intro', ''))}</p>"
                 f"<form method='post' action='/submit'>{fs}<br><button type='submit'>{E(d.get('button', 'Send'))}</button></form>")
    if s == "survey" and path == "/":
        parts = []
        for k, qq in enumerate(d["questions"]):
            if qq["type"] == "scale":
                opts = "".join(f'<label class="opt"><input type="radio" name="{qq["id"]}" value="{v}"> {v}</label>' for v in range(1, 6))
                parts.append(f"<label>{k + 1}. {E(qq['text'])} <span class='muted'>(1 = poor, 5 = excellent)</span></label>{opts}")
            elif qq["type"] == "multi":
                parts.append(field_html({"name": qq["id"], "label": f"{k + 1}. {qq['text']}", "type": "checkboxes", "options": qq["options"]}))
            elif qq["type"] == "single":
                parts.append(field_html({"name": qq["id"], "label": f"{k + 1}. {qq['text']}", "type": "radio", "options": qq["options"]}))
            else:
                parts.append(field_html({"name": qq["id"], "label": f"{k + 1}. {qq['text']}", "type": "textarea"}))
        return T("Survey", f"<h2>{E(d['heading'])}</h2><form method='post' action='/submit'>{''.join(parts)}<br><button>Submit survey</button></form>")
    if s == "booking" and path == "/":
        err = "<p class='err'>That slot is not available. Pick another time.</p>" if q.get("error") else ""
        rows = "".join(f"<tr><td>{E(dt)}</td>" + "".join(
            f"<td>{'<span class=muted>full</span>' if t in d.get('full', {}).get(dt, []) else 'open'}</td>" for t in d["times"]) + "</tr>"
            for dt in d["dates"])
        avail = f"<h3>Availability</h3><table><tr><th>Date</th>{''.join(f'<th>{E(t)}</th>' for t in d['times'])}</tr>{rows}</table>"
        form = (field_html({"name": "date", "label": "Date", "type": "select", "options": d["dates"]}) +
                field_html({"name": "time", "label": "Time", "type": "radio", "options": d["times"]}) +
                field_html({"name": "party", "label": "Party size", "type": "select", "options": [str(i) for i in range(1, 11)]}) +
                field_html({"name": "name", "label": "Name for the booking", "type": "text"}) +
                field_html({"name": "notes", "label": "Notes", "type": "textarea"}))
        return T("Book", f"<h2>{E(d['heading'])}</h2>{err}{avail}<form method='post' action='/book'>{form}<br><button>Book now</button></form>")
    if s == "verify":
        if path == "/":
            return T("Home", f"<h2>{E(d['heading'])}</h2><p><a href='/orders'>Order history</a> &middot; <a href='/verify'>Verification form</a></p>")
        if path == "/orders":
            rows = d["orders"]
            qq = q.get("q", "").lower()
            if qq:
                rows = [r for r in rows if any(qq in str(v).lower() for v in r.values())]
            per = 10
            pg = max(1, _int(q.get("page", "1"), 1))
            npg = max(1, (len(rows) + per - 1) // per)
            cols = d["order_cols"]
            tr = "".join("<tr>" + "".join(f"<td>{E(str(r[c]))}</td>" for c in cols) + "</tr>" for r in rows[(pg - 1) * per: pg * per])
            pager = " ".join(f"<a href='/orders?page={i}&q={quote(q.get('q', ''))}'>{'<b>%d</b>' % i if i == pg else i}</a>" for i in range(1, npg + 1))
            return T("Orders", f"<h2>Order history</h2><form method='get'><input type='text' name='q' value='{E(q.get('q', ''))}' placeholder='Search'>"
                     f"<button>Search</button></form><table><tr>{''.join(f'<th>{E(c)}</th>' for c in cols)}</tr>{tr}</table><p>Page: {pager}</p>")
        if path == "/verify":
            fs = "".join(field_html({"name": k, "label": lab, "type": "text"}, i == 0) for i, (k, lab) in enumerate(zip(d["verify_fields"], d["verify_labels"])))
            return T("Verify", f"<h2>Verification</h2><form method='post' action='/verify'>{fs}<br><button>Submit</button></form>")
    if s == "wizard":
        steps = d["steps"]
        if path == "/":
            return T("Welcome", f"<h2>{E(d['heading'])}</h2><p>{E(d.get('intro', ''))}</p><a class='btn' href='/step/1'>Get started</a>")
        if path.startswith("/step/"):
            k = _int(path.rsplit("/", 1)[-1], 1)
            if 1 <= k <= len(steps):
                fs = "".join(field_html(f, i == 0) for i, f in enumerate(steps[k - 1]["fields"]))
                return T(f"Step {k}", f"<h2>Step {k} of {len(steps)}: {E(steps[k - 1]['title'])}</h2>"
                         f"<form method='post' action='/step/{k}'>{fs}<br><button>{'Create account' if k == len(steps) else 'Next'}</button></form>")
        if path == "/done":
            return T("Done", "<h2>Account created</h2><p class='ok'>Your account is ready.</p>")
    if s == "shop":
        prods = d["products"]
        bysku = {p["sku"]: p for p in prods}
        if path == "/":
            sel = prods
            cat = q.get("cat", "")
            if cat:
                sel = [p for p in sel if p["category"] == cat]
            qq = q.get("q", "").lower()
            if qq:
                sel = [p for p in sel if qq in p["name"].lower()]
            so = q.get("sort", "")
            if so == "price_asc":
                sel = sorted(sel, key=lambda p: p["price"])
            elif so == "price_desc":
                sel = sorted(sel, key=lambda p: -p["price"])
            elif so == "rating":
                sel = sorted(sel, key=lambda p: -p["rating"])
            cats = sorted({p["category"] for p in prods})
            side = "Categories: " + " | ".join([f"<a href='/'>All</a>"] + [f"<a href='/?cat={quote(c)}'>{E(c)}</a>" for c in cats])
            sorter = ("<form method='get' style='margin:10px 0'><input type='hidden' name='cat' value='%s'><input type='text' name='q' placeholder='Search products' value='%s'> "
                      "<select name='sort'><option value=''>Sort: featured</option><option value='price_asc'>Price: low to high</option>"
                      "<option value='price_desc'>Price: high to low</option><option value='rating'>Rating</option></select> <button>Apply</button></form>") % (E(cat), E(q.get("q", "")))
            cards = "".join(f"<div class='card'><a href='/item/{p['sku']}'><b>{E(p['name'])}</b></a><br><span class='muted'>{E(p['category'])}</span>"
                            f"<br>${p['price']:.2f} &middot; rating {p['rating']:.1f}</div>" for p in sel)
            return T("Shop", f"<p>{side}</p>{sorter}<div class='grid'>{cards or 'No products.'}</div>")
        if path.startswith("/item/"):
            p = bysku.get(path.rsplit("/", 1)[-1])
            if p:
                return T(p["name"], f"<h2>{E(p['name'])}</h2><p>{E(p.get('desc', ''))}</p><p>Category: {E(p['category'])}<br>Price: <b>${p['price']:.2f}</b><br>"
                         f"Rating: {p['rating']:.1f} / 5<br>SKU: {p['sku']}</p><form method='post' action='/cart/add'><input type='hidden' name='sku' value='{p['sku']}'>"
                         f"<label>Quantity</label><input type='number' name='qty' value='1' min='1'><br><button>Add to cart</button></form>")
        if path == "/cart":
            rows = "".join(f"<tr><td>{E(bysku[k]['name'])}</td><td>${bysku[k]['price']:.2f}</td><td><form method='post' action='/cart/update'>"
                           f"<input type='hidden' name='sku' value='{k}'><input type='number' name='qty' value='{v}' min='0' style='width:70px'> <button>Update</button></form></td></tr>"
                           for k, v in st["cart"].items())
            return T("Cart", f"<h2>Your cart</h2><table><tr><th>Item</th><th>Price</th><th>Quantity (0 removes)</th></tr>{rows}</table>"
                     f"<a class='btn' href='/checkout'>Proceed to checkout</a>")
        if path == "/checkout":
            form = (field_html({"name": "name", "label": "Full name", "type": "text"}, True) +
                    field_html({"name": "address", "label": "Shipping address", "type": "text"}) +
                    field_html({"name": "shipping", "label": "Shipping method", "type": "radio", "options": ["Standard", "Express", "Pickup"]}))
            return T("Checkout", f"<h2>Checkout</h2><form method='post' action='/checkout'>{form}<br><button>Place order</button></form>")
        if path.startswith("/order/"):
            return T("Order placed", f"<h2>Order {E(path.rsplit('/', 1)[-1])} placed</h2><p class='ok'>Thank you for your order.</p>")
    if s == "crm":
        recs = list(st["records"].values())
        if path in ("/", "/customers"):
            qq = q.get("q", "").lower()
            if qq:
                recs = [r for r in recs if qq in r["name"].lower() or qq in r["email"].lower() or qq in r["city"].lower()]
            per = 8
            pg = max(1, _int(q.get("page", "1"), 1))
            npg = max(1, (len(recs) + per - 1) // per)
            tr = "".join(f"<tr><td>{E(r['id'])}</td><td><a href='/customer/{r['id']}'>{E(r['name'])}</a></td><td>{E(r['email'])}</td><td>{E(r['city'])}</td><td>{E(r['tier'])}</td></tr>"
                         for r in recs[(pg - 1) * per: pg * per])
            pager = " ".join(f"<a href='/customers?page={i}&q={quote(q.get('q', ''))}'>{'<b>%d</b>' % i if i == pg else i}</a>" for i in range(1, npg + 1))
            return T("Customers", f"<h2>Customers</h2><form method='get' action='/customers'><input type='text' name='q' placeholder='Search name, email, city' value='{E(q.get('q', ''))}'> <button>Search</button></form>"
                     f"<table><tr><th>ID</th><th>Name</th><th>Email</th><th>City</th><th>Tier</th></tr>{tr}</table><p>Page: {pager}</p>")
        if path.startswith("/customer/"):
            r = st["records"].get(path.rsplit("/", 1)[-1])
            if r:
                saved = "<p class='ok'>Saved.</p>" if q.get("saved") else ""
                def inp(k, lab):
                    return f"<label>{lab}</label><input type='text' name='{k}' value='{E(r[k])}'>"
                tiers = "".join(f"<option{' selected' if t == r['tier'] else ''}>{t}</option>" for t in d["tiers"])
                return T(r["name"], f"<h2>Edit customer {E(r['id'])}</h2>{saved}<form method='post' action='/customer/{r['id']}'>"
                         f"{inp('name', 'Name')}{inp('email', 'Email')}{inp('phone', 'Phone')}{inp('city', 'City')}"
                         f"<label>Tier</label><select name='tier'>{tiers}</select>"
                         f"<label class='opt'><input type='checkbox' name='active' value='yes'{' checked' if r['active'] else ''}> Active</label><br><button>Save</button></form>"
                         f"<p><a href='/customers'>Back to list</a></p>")
    if s == "todo" and path == "/":
        rows = "".join(f"<tr><td>{'<s>%s</s>' % E(x['title']) if x['done'] else E(x['title'])}</td><td>{E(x['priority'])}</td>"
                       f"<td>{'done' if x['done'] else 'open'}</td><td><form method='post' action='/toggle/{x['id']}' style='display:inline'><button>{'Reopen' if x['done'] else 'Mark done'}</button></form> "
                       f"<form method='post' action='/delete/{x['id']}' style='display:inline'><button style='background:#a33'>Delete</button></form></td></tr>" for x in st["items"])
        add = ("<form method='post' action='/add'><label>New task</label><input type='text' name='title'> "
               "<select name='priority'><option>Normal</option><option>High</option><option>Low</option></select> <button>Add</button></form>")
        return T("Tasks", f"<h2>{E(d.get('heading', 'Tasks'))}</h2><table><tr><th>Task</th><th>Priority</th><th>Status</th><th></th></tr>{rows}</table>{add}")
    if s == "settings" and path in ("/", "/settings"):
        cur = st["settings"]
        saved = "<p class='ok'>Settings saved.</p>" if q.get("saved") else ""
        parts = []
        for k, spec in d["schema"].items():
            lab = spec["label"]
            if spec["type"] == "checkbox":
                parts.append(f"<label class='opt'><input type='checkbox' name='{k}' value='yes'{' checked' if cur.get(k) else ''}> {E(lab)}</label><br>")
            elif spec["type"] == "select":
                o = "".join(f"<option{' selected' if str(x) == str(cur.get(k)) else ''}>{E(str(x))}</option>" for x in spec["options"])
                parts.append(f"<label>{E(lab)}</label><select name='{k}'>{o}</select>")
            elif spec["type"] == "radio":
                o = "".join(f"<label class='opt'><input type='radio' name='{k}' value='{E(x)}'{' checked' if x == cur.get(k) else ''}> {E(x)}</label>" for x in spec["options"])
                parts.append(f"<label>{E(lab)}</label>{o}")
            else:
                parts.append(f"<label>{E(lab)}</label><input type='text' name='{k}' value='{E(str(cur.get(k, '')))}'>")
        return T("Settings", f"<h2>Account settings</h2>{saved}<form method='post' action='/settings'>{''.join(parts)}<br><button>Save settings</button></form>")
    if s == "blog":
        posts = d["posts"]
        if path == "/":
            cats = sorted({p["category"] for p in posts})
            return T("Home", f"<h2>{E(d['heading'])}</h2><p>Browse by topic:</p><nav class='side'>" +
                     "".join(f"<a href='/category/{quote(c)}'>{E(c)}</a>" for c in cats) + "</nav><p><a href='/reading-list'>My reading list</a></p>")
        if path.startswith("/category/"):
            from urllib.parse import unquote
            c = unquote(path[len("/category/"):])
            sel = [p for p in posts if p["category"] == c]
            per = 4
            pg = max(1, _int(q.get("page", "1"), 1))
            npg = max(1, (len(sel) + per - 1) // per)
            items = "".join(f"<li><a href='/post/{p['slug']}'>{E(p['title'])}</a> <span class='muted'>by {E(p['author'])}</span></li>" for p in sel[(pg - 1) * per: pg * per])
            pager = " ".join(f"<a href='/category/{quote(c)}?page={i}'>{'<b>%d</b>' % i if i == pg else i}</a>" for i in range(1, npg + 1))
            return T(c, f"<h2>{E(c)}</h2><ul>{items}</ul><p>Page: {pager}</p>")
        if path.startswith("/post/"):
            p = next((x for x in posts if x["slug"] == path.rsplit("/", 1)[-1]), None)
            if p:
                saved = p["slug"] in st["reading_list"]
                btn = ("<p class='muted'>In your reading list.</p>" if saved else
                       f"<form method='post' action='/save/{p['slug']}'><button>Save to reading list</button></form>")
                return T(p["title"], f"<h2>{E(p['title'])}</h2><p class='muted'>by {E(p['author'])} &middot; {E(p['category'])}</p><p>{E(p['body'])}</p>{btn}")
        if path == "/reading-list":
            bys = {p["slug"]: p for p in posts}
            items = "".join(f"<li>{E(bys[s_]['title'])} <form method='post' action='/unsave/{s_}' style='display:inline'><button>Remove</button></form></li>" for s_ in st["reading_list"])
            return T("Reading list", f"<h2>My reading list</h2><ul>{items or '<li>(empty)</li>'}</ul>")
    if s == "login":
        if path in ("/", "/login"):
            err = "<p class='err'>Wrong username or password.</p>" if q.get("error") else ""
            return T("Sign in", f"<h2>Sign in</h2>{err}<form method='post' action='/login'>"
                     + field_html({"name": "username", "label": "Username", "type": "text"}, True)
                     + field_html({"name": "password", "label": "Password", "type": "password"}) + "<br><button>Sign in</button></form>")
        if path == "/profile":
            if not st["user"]:
                return 302, "/login"
            pr = st["profiles"][st["user"]]
            saved = "<p class='ok'>Profile updated.</p>" if q.get("saved") else ""
            tz = "".join(f"<option{' selected' if t == pr.get('timezone') else ''}>{t}</option>" for t in d["timezones"])
            return T("Profile", f"<h2>Profile of {E(st['user'])}</h2>{saved}<form method='post' action='/profile'>"
                     f"<label>Display name</label><input type='text' name='display_name' value='{E(pr.get('display_name', ''))}'>"
                     f"<label>Email</label><input type='text' name='email' value='{E(pr.get('email', ''))}'>"
                     f"<label>Time zone</label><select name='timezone'>{tz}</select><br><button>Save profile</button></form>"
                     f"<form method='post' action='/logout'><button style='background:#777'>Sign out</button></form>")
    if s == "static":
        pg_ = d.get("pages", {}).get(path)
        if pg_ is not None:
            return T(pg_["title"], pg_["html"])
    return 404, page(cfg, "Not found", "<h2>Page not found</h2><p><a href='/'>Home</a></p>")


# =============================================================================== server

def save_state(path: str, st: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def main() -> None:
    # OSWorld's guest server runs Flask with debug=True (Werkzeug reloader), so every process it
    # launches inherits WERKZEUG_RUN_MAIN=true and WERKZEUG_SERVER_FD=<its listening socket>.
    # Werkzeug's run_simple then tries to serve on that (closed) inherited fd instead of binding
    # our port, crashes, and nothing listens on :8765 (VM run2: all 13 http-oracle tasks got
    # "Connection refused"). Drop the inherited reloader state before starting our server.
    for var in ("WERKZEUG_SERVER_FD", "WERKZEUG_RUN_MAIN"):
        os.environ.pop(var, None)
    from flask import Flask, Response, redirect, request, send_from_directory
    cfg_path = sys.argv[1]
    with open(cfg_path) as f:
        cfg = json.load(f)
    state_path = cfg["state_path"]
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    holder = {"st": initial_state(cfg)}
    save_state(state_path, holder["st"])
    app = Flask(__name__)
    files_dir = cfg.get("files_dir")

    @app.route("/files/<path:name>")
    def files(name):
        return send_from_directory(files_dir, name, as_attachment=True)

    @app.route("/", defaults={"p": ""}, methods=["GET", "POST"])
    @app.route("/<path:p>", methods=["GET", "POST"])
    def any_(p):
        path = "/" + p
        if request.method == "POST":
            form = {k: request.form.getlist(k) for k in request.form.keys()}
            holder["st"], loc = apply(cfg, holder["st"], path, form)
            save_state(state_path, holder["st"])
            return redirect(loc, code=303)
        code, body = render(cfg, holder["st"], path, {k: request.args.get(k, "") for k in request.args})
        if code == 302:
            return redirect(body, code=302)
        return Response(body, status=code, mimetype="text/html")

    app.run(host="127.0.0.1", port=int(cfg.get("port", 8765)), debug=False, threaded=False)


if __name__ == "__main__":
    main()
