"""Chrome / web families on the locally served cua22 web app (runs inside the VM)."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Tuple

from ..core import HOME, VIRTUAL_PREFIX, Builder, Family, register, rule, vm_file
from ..grammar import join_and
from ..vocab import DOMAINS, PRODUCTS, STREETS
from ..webapp import cua22web as W

WEBDIR = HOME + "/.cua22web"
STATE = WEBDIR + "/state.json"
PORT = 8765
URL = f"http://localhost:{PORT}"
APP_SRC = open(os.path.join(os.path.dirname(W.__file__), "cua22web.py")).read()
BOOKMARKS = HOME + "/.config/google-chrome/Default/Bookmarks"

HTTP_ORACLE = ("import json,sys,urllib.request,urllib.parse\n"
               "for p,f in json.loads(sys.argv[1]):\n"
               "    urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:%d'+p, "
               "data=urllib.parse.urlencode(f, doseq=True).encode()), timeout=20).read()\n" % PORT)


def F(**kw) -> Dict[str, List[str]]:
    out = {}
    for k, v in kw.items():
        if v is None or v is False:
            continue
        if v is True:
            out[k] = ["yes"]
        elif isinstance(v, list):
            out[k] = [str(x) for x in v]
        else:
            out[k] = [str(v)]
    return out


def chrome_steps(b: Builder, url: str) -> None:
    b.launch(["google-chrome", "--remote-debugging-port=1337", url])
    b.launch(["socat", "tcp-listen:9222,fork", "tcp:localhost:1337"])
    b.sleep(3)
    b.activate("Google Chrome")


class WebFamily(Family):
    domain = "chrome"
    apps = ["chrome"]
    vm_oracle_kind = "http"

    def start(self, b: Builder, cfg: Dict[str, Any], path: str = "/", chrome: bool = True,
              files_dir: str | None = None) -> Dict[str, Any]:
        cfg = dict(cfg, state_path=STATE, port=PORT)
        if files_dir:
            cfg["files_dir"] = files_dir
        b.put(WEBDIR + "/cua22web.py", APP_SRC)
        b.put(WEBDIR + "/site.json", json.dumps(cfg, indent=1))
        b.put(STATE, json.dumps(W.initial_state(cfg), indent=1, sort_keys=True), upload=False)
        b.launch(["python", WEBDIR + "/cua22web.py", WEBDIR + "/site.json"])
        b.sleep(3)
        if chrome:
            chrome_steps(b, URL + path)
        return cfg

    def run(self, cfg, actions) -> Dict[str, Any]:
        st = W.initial_state(cfg)
        for p, f in actions:
            st, _ = W.apply(cfg, st, p, f)
        return st

    def oracle_actions(self, b: Builder, cfg, actions) -> Dict[str, Any]:
        st = self.run(cfg, actions)
        b.oracle(STATE, json.dumps(st, indent=1, sort_keys=True))
        b.vm_oracle = [{"type": "execute", "parameters": {"command": ["python", "-c", HTTP_ORACLE, json.dumps(actions)], "shell": False}},
                       {"type": "sleep", "parameters": {"seconds": 1}}]
        return st

    def perturb_actions(self, b: Builder, cfg, label, actions) -> None:
        b.perturb(label, {STATE: json.dumps(self.run(cfg, actions), indent=1, sort_keys=True)})

    def check(self, b: Builder, rules: List[Dict[str, Any]]) -> None:
        b.evaluator = {"func": "check_json", "result": vm_file(STATE, dest="web_state.json"), "expected": rule({"expect": rules})}


def eq(key, ref):
    return {"key": key, "method": "eq", "ref": ref}


def describe(vals: Dict[str, Any], labels: Dict[str, str]) -> str:
    parts = []
    for k, v in vals.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, list):
            v = join_and(v) if v else "none"
        parts.append(f"{labels[k]}: {v}")
    return "; ".join(parts)


# ============================================================================== contact form

@register
class WebContactForm(WebFamily):
    name = "web_contact_form"
    skills = ["form-filling", "web"]
    clauses = [
        "fill in the form on the open page with these details and submit it — {details}{extra}",
        "submit the web form using {details}{extra}",
        "complete and send the form: {details}{extra}",
        "enter the following into the form and press the submit button: {details}{extra}",
        "use the page in Chrome to send a request with {details}{extra}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        heading, topics = rng.choice([("Contact support", ["Billing", "Technical issue", "Account access", "Feature request", "Other"]),
                                      ("Request a quote", ["Printing", "Catering", "Installation", "Maintenance", "Consulting"]),
                                      ("Report a facility issue", ["Heating", "Lighting", "Plumbing", "Cleaning", "Furniture"]),
                                      ("Event registration", ["Workshop", "Keynote", "Networking", "Panel", "Tour"])])
        fields = [{"name": "name", "label": "Full name", "type": "text"},
                  {"name": "email", "label": "Email", "type": "email"}]
        if rng.random() < 0.5:
            fields.append({"name": "phone", "label": "Phone", "type": "text"})
        if rng.random() < 0.4:
            fields.append({"name": "company", "label": "Company", "type": "text"})
        fields.append({"name": "topic", "label": "Topic", "type": "select", "options": topics})
        if rng.random() < 0.6:
            fields.append({"name": "priority", "label": "Priority", "type": "radio", "options": ["Low", "Normal", "Urgent"]})
        if rng.random() < 0.4:
            fields.append({"name": "channels", "label": "Preferred contact", "type": "checkboxes", "options": ["Email", "Phone", "SMS"]})
        fields.append({"name": "message", "label": "Message", "type": "textarea"})
        if rng.random() < 0.6:
            fields.append({"name": "subscribe", "label": "Send me the monthly newsletter", "type": "checkbox"})
        rng.shuffle(fields[2:-1]) if False else None
        cfg = {"site": "contact", "title": rng.choice(["Helpdesk", "Front Office", "Service Portal", v.one("company")]),
               "color": rng.choice(["#2b5797", "#1e7145", "#603cba", "#b91d47", "#00aba9"]),
               "data": {"heading": heading, "fields": fields, "button": rng.choice(["Send", "Submit", "Send request"])}}
        person = v.person()
        vals: Dict[str, Any] = {}
        for f in fields:
            n = f["name"]
            if n == "name":
                vals[n] = person
            elif n == "email":
                vals[n] = f"{person.split()[0].lower()}.{person.split()[1].lower()}@{rng.choice(DOMAINS)}"
            elif n == "phone":
                vals[n] = f"+1 555 {rng.randint(100, 999)} {rng.randint(1000, 9999)}"
            elif n == "company":
                vals[n] = v.one("company")
            elif n == "topic":
                vals[n] = rng.choice(topics)
            elif n == "priority":
                vals[n] = rng.choice(["Low", "Normal", "Urgent"])
            elif n == "channels":
                vals[n] = [o for o in f["options"] if rng.random() < 0.5] or ["Email"]
            elif n == "message":
                vals[n] = rng.choice([f"Please call me about the {v.one('term')} for {v.one('project')}.",
                                      f"The {v.one('topic')} in {v.one('city')} needs attention.",
                                      f"Order {rng.randint(1000, 9999)} arrived damaged."])
            elif n == "subscribe":
                vals[n] = rng.random() < 0.5
        cfg = self.start(b, cfg)
        labels = {f["name"]: f["label"] for f in fields}
        extra = ""
        if "subscribe" in vals:
            extra = ". " + ("Tick the newsletter box" if vals["subscribe"] else "Leave the newsletter box unticked")
        b.say(details=describe(vals, labels), extra=extra)
        self.oracle_actions(b, cfg, [("/submit", F(**vals))])
        self.check(b, [eq(["last", k], val) for k, val in vals.items()])
        bad = dict(vals)
        bad["topic"] = [t for t in topics if t != vals["topic"]][0]
        self.perturb_actions(b, cfg, "wrong_select", [("/submit", F(**bad))])
        bad = dict(vals)
        bad["email"] = vals["email"].replace("@", ".")
        self.perturb_actions(b, cfg, "email_typo", [("/submit", F(**bad))])
        if "subscribe" in vals:
            bad = dict(vals, subscribe=not vals["subscribe"])
            self.perturb_actions(b, cfg, "checkbox_wrong", [("/submit", F(**bad))])
        b.est_steps = 2 + len(fields) + 1


# ============================================================================== signup wizard

@register
class WebSignupWizard(WebFamily):
    name = "web_signup_wizard"
    skills = ["form-filling", "multi-page", "web"]
    clauses = [
        "sign up on the open site with a new account. Step 1: {s1}. Step 2: {s2}. Step 3: {s3}",
        "go through the three-step registration: {s1}; then {s2}; finally {s3}",
        "create an account using the signup wizard — first page {s1}, second page {s2}, last page {s3}",
        "register on this site ({s1} / {s2} / {s3}) and finish the wizard",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        countries = rng.sample(["Canada", "Germany", "Japan", "Brazil", "Kenya", "Norway", "Spain", "India", "Chile", "Ireland"], 6)
        plans = rng.choice([["Basic", "Pro", "Team"], ["Free", "Plus", "Business"], ["Starter", "Growth", "Scale"]])
        steps = [{"title": "Account", "fields": [{"name": "full_name", "label": "Full name", "type": "text"},
                                                 {"name": "username", "label": "Username", "type": "text"},
                                                 {"name": "email", "label": "Email", "type": "email"}]},
                 {"title": "Address", "fields": [{"name": "street", "label": "Street address", "type": "text"},
                                                 {"name": "city", "label": "City", "type": "text"},
                                                 {"name": "postcode", "label": "Postal code", "type": "text"},
                                                 {"name": "country", "label": "Country", "type": "select", "options": countries}]},
                 {"title": "Preferences", "fields": [{"name": "plan", "label": "Plan", "type": "radio", "options": plans},
                                                     {"name": "contact", "label": "Contact me via", "type": "select", "options": ["Email", "Phone", "Never"]},
                                                     {"name": "newsletter", "label": "Subscribe to product news", "type": "checkbox"}]}]
        cfg = {"site": "wizard", "title": v.one("company"), "color": rng.choice(["#2d89ef", "#00a300", "#9f00a7"]),
               "data": {"heading": "Create your account", "intro": "It only takes three steps.", "steps": steps}}
        person = v.person()
        f, l = person.split()
        vals = {"full_name": person, "username": f"{f.lower()}{rng.randint(10, 99)}", "email": f"{f.lower()}@{rng.choice(DOMAINS)}",
                "street": f"{rng.randint(1, 250)} {rng.choice(STREETS)}", "city": v.one("city"), "postcode": str(rng.randint(10000, 99999)),
                "country": rng.choice(countries), "plan": rng.choice(plans), "contact": rng.choice(["Email", "Phone", "Never"]),
                "newsletter": rng.random() < 0.5}
        cfg = self.start(b, cfg)
        s1 = f"full name {vals['full_name']}, username {vals['username']}, email {vals['email']}"
        s2 = f"address {vals['street']}, {vals['city']} {vals['postcode']}, {vals['country']}"
        s3 = f"the {vals['plan']} plan, contact via {vals['contact']}, " + ("subscribe to product news" if vals["newsletter"] else "no product news")
        b.say(s1=s1, s2=s2, s3=s3)
        acts = [("/step/1", F(full_name=vals["full_name"], username=vals["username"], email=vals["email"])),
                ("/step/2", F(street=vals["street"], city=vals["city"], postcode=vals["postcode"], country=vals["country"])),
                ("/step/3", F(plan=vals["plan"], contact=vals["contact"], newsletter=vals["newsletter"]))]
        self.oracle_actions(b, cfg, acts)
        self.check(b, [eq(["last", k], val) for k, val in vals.items()])
        self.perturb_actions(b, cfg, "abandoned_at_step3", acts[:2])
        wrong = acts[:2] + [("/step/3", F(plan=[x for x in plans if x != vals["plan"]][0], contact=vals["contact"], newsletter=vals["newsletter"]))]
        self.perturb_actions(b, cfg, "wrong_plan", wrong)
        b.est_steps = 14


# ============================================================================== shop

def make_products(b: Builder, n: int):
    rng, v = b.rng, b.v
    names = v.products(min(n, 20))
    prods = []
    for i, nm in enumerate(names):
        prods.append({"sku": f"P{rng.randint(100, 999)}{i}", "name": nm + rng.choice(["", " Pro", " Mini", " Classic", " XL"]),
                      "category": PRODUCTS[nm], "price": round(rng.uniform(4, 180), 2), "rating": round(rng.uniform(2.5, 5.0), 1),
                      "desc": f"A reliable {nm.lower()} for everyday use."})
    seen = set()
    for pp in prods:  # unique names and prices
        while pp["name"] in seen:
            pp["name"] += " II"
        seen.add(pp["name"])
    prices = set()
    for pp in prods:
        while pp["price"] in prices:
            pp["price"] = round(pp["price"] + 0.37, 2)
        prices.add(pp["price"])
    return prods


@register
class WebShopOrder(WebFamily):
    name = "web_shop_order"
    skills = ["e-commerce", "navigation", "form-filling"]
    clauses = [
        "order {items} from the online shop and check out with name {name}, address {addr} and {ship} shipping",
        "buy {items}; at checkout use {name}, {addr}, shipping method {ship}",
        "put {items} in the cart and place the order (name: {name}; address: {addr}; shipping: {ship})",
        "using the store in Chrome, purchase {items} and complete checkout for {name} at {addr} with {ship} delivery",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        prods = make_products(b, rng.randint(12, 18))
        cfg = self.start(b, {"site": "shop", "title": rng.choice(["Corner Store", "Gadget Barn", "Daily Goods", v.one("company") + " Shop"]),
                             "color": rng.choice(["#ee1111", "#da532c", "#2b5797", "#1e7145"]), "data": {"products": prods}})
        pick = rng.sample(prods, rng.randint(1, 3))
        qty = {pp["sku"]: rng.randint(1, 4) for pp in pick}
        name, addr = v.person(), f"{rng.randint(1, 300)} {rng.choice(STREETS)}, {v.one('city')}"
        ship = rng.choice(["Standard", "Express", "Pickup"])
        items = join_and([f"{qty[pp['sku']]} x {pp['name']}" for pp in pick])
        b.say(items=items, name=name, addr=addr, ship=ship)
        acts = [("/cart/add", F(sku=pp["sku"], qty=qty[pp["sku"]])) for pp in pick]
        acts.append(("/checkout", F(name=name, address=addr, shipping=ship)))
        self.oracle_actions(b, cfg, acts)
        self.check(b, [eq(["last_order", "items"], qty), eq(["last_order", "name"], name),
                       eq(["last_order", "address"], addr), eq(["last_order", "shipping"], ship)])
        wrongq = [("/cart/add", F(sku=pp["sku"], qty=qty[pp["sku"]] + (1 if i == 0 else 0))) for i, pp in enumerate(pick)] + [acts[-1]]
        self.perturb_actions(b, cfg, "wrong_quantity", wrongq)
        other = next(pp for pp in prods if pp not in pick)
        self.perturb_actions(b, cfg, "extra_item", acts[:-1] + [("/cart/add", F(sku=other["sku"], qty=1)), acts[-1]])
        self.perturb_actions(b, cfg, "not_checked_out", acts[:-1])
        b.est_steps = 4 + 4 * len(pick) + 5


@register
class WebShopConstraint(WebFamily):
    name = "web_shop_constraint"
    skills = ["e-commerce", "comparison", "filtering", "reasoning"]
    clauses = [
        "buy one unit of {desc} and check out as {name}, {addr}, {ship} shipping",
        "find {desc} in the shop, order a single one, and complete checkout ({name}; {addr}; {ship})",
        "purchase exactly one of {desc}; checkout details: {name}, {addr}, {ship} delivery",
        "add {desc} to the cart (quantity 1) and place the order for {name} at {addr} with {ship} shipping",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        prods = make_products(b, rng.randint(14, 20))
        cats = sorted({pp["category"] for pp in prods})
        cat = rng.choice([c for c in cats if sum(pp["category"] == c for pp in prods) >= 2] or cats)
        inc = [pp for pp in prods if pp["category"] == cat]
        mode = rng.choice(["cheapest", "priciest", "best_rated_under"])
        if mode == "cheapest":
            target = min(inc, key=lambda x: x["price"])
            desc = f"the cheapest product in the {cat} category"
        elif mode == "priciest":
            target = max(inc, key=lambda x: x["price"])
            desc = f"the most expensive {cat} product"
        else:
            cap = round(sorted(pp["price"] for pp in prods)[len(prods) // 2] + 0.01, 2)
            under = [pp for pp in prods if pp["price"] < cap]
            best = max(pp["rating"] for pp in under)
            tops = [pp for pp in under if pp["rating"] == best]
            target = min(tops, key=lambda x: x["price"])
            desc = f"the highest-rated product priced under ${cap:.2f} (if several tie on rating, the cheapest of them)"
        name, addr = v.person(), f"{rng.randint(1, 300)} {rng.choice(STREETS)}, {v.one('city')}"
        ship = rng.choice(["Standard", "Express", "Pickup"])
        cfg = self.start(b, {"site": "shop", "title": rng.choice(["Value Mart", "Shopfront", "Market Hall"]),
                             "color": rng.choice(["#ee1111", "#2b5797"]), "data": {"products": prods}})
        b.say(desc=desc, name=name, addr=addr, ship=ship)
        co = ("/checkout", F(name=name, address=addr, shipping=ship))
        self.oracle_actions(b, cfg, [("/cart/add", F(sku=target["sku"], qty=1)), co])
        self.check(b, [eq(["last_order", "items"], {target["sku"]: 1}), eq(["last_order", "name"], name),
                       eq(["last_order", "shipping"], ship)])
        wrong = next((pp for pp in sorted(prods, key=lambda x: x["price"]) if pp is not target), None)
        self.perturb_actions(b, cfg, "wrong_product", [("/cart/add", F(sku=wrong["sku"], qty=1)), co])
        self.perturb_actions(b, cfg, "two_units", [("/cart/add", F(sku=target["sku"], qty=2)), co])
        b.est_steps = 12


# ============================================================================== CRM

@register
class WebCrmUpdate(WebFamily):
    name = "web_crm_update"
    skills = ["search", "record-editing", "web"]
    clauses = [
        "in the customer database, update {who}: {changes}",
        "find the customer {who} and {changes}",
        "edit {who}'s record ({changes}), then save",
        "the record of {who} is out of date — {changes}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        n = rng.randint(20, 40)
        tiers = ["Bronze", "Silver", "Gold", "Platinum"]
        recs = []
        used = set()
        for i in range(n):
            nm = v.person()
            while nm in used:
                nm = v.person()
            used.add(nm)
            f, l = nm.split()
            recs.append({"id": f"C{1000 + i * 7 + rng.randint(0, 6)}", "name": nm, "email": f"{f.lower()}.{l.lower()}@{rng.choice(DOMAINS)}",
                         "phone": f"555-{rng.randint(1000, 9999)}", "city": v.one("city"), "tier": rng.choice(tiers), "active": rng.random() < 0.85})
        rng.shuffle(recs)
        t = rng.randrange(n)
        target = recs[t]
        decoy_i = (t + rng.randint(3, n - 3)) % n
        recs[decoy_i]["name"] = recs[decoy_i]["name"].split()[0] + " " + target["name"].split()[1]
        recs[decoy_i]["email"] = recs[decoy_i]["name"].split()[0].lower() + "." + target["name"].split()[1].lower() + "@" + rng.choice(DOMAINS)
        cfg = self.start(b, {"site": "crm", "title": "Customer Records", "color": "#555", "data": {"records": recs, "tiers": tiers},
                             "nav": [("Customers", "/customers")]}, path="/customers")
        changes: Dict[str, Any] = {}
        opts = ["email", "phone", "tier", "city", "active"]
        for k in rng.sample(opts, rng.randint(1, 3)):
            if k == "email":
                changes[k] = target["name"].split()[0].lower() + rng.choice(["", "." + target["name"].split()[1].lower()]) + "@" + rng.choice(["newmail.test", "corp.example"])
            elif k == "phone":
                changes[k] = f"555-{rng.randint(1000, 9999)}"
            elif k == "tier":
                changes[k] = rng.choice([x for x in tiers if x != target["tier"]])
            elif k == "city":
                changes[k] = rng.choice([c for c in v.items("city") if c != target["city"]])
            else:
                changes[k] = not target["active"]
        desc = []
        for k, val in changes.items():
            if k == "active":
                desc.append("mark the customer as " + ("active" if val else "inactive"))
            else:
                desc.append(f"{rng.choice(['set', 'change'])} the {k} to {val}")
        who = f"{target['name']} ({target['city']})" if rng.random() < 0.5 else target["name"]
        b.say(who=who, changes=join_and(desc))
        new = dict(target, **changes)
        form = F(name=new["name"], email=new["email"], phone=new["phone"], city=new["city"], tier=new["tier"], active=new["active"])
        self.oracle_actions(b, cfg, [(f"/customer/{target['id']}", form)])
        decoy = recs[decoy_i]
        rules = [eq(["records", target["id"], k], val) for k, val in changes.items()]
        rules += [eq(["records", target["id"], "name"], target["name"]), eq(["records", decoy["id"]], decoy)]
        self.check(b, rules)
        dform = F(name=decoy["name"], email=dict(decoy, **{k: vv for k, vv in changes.items() if k == "email"})["email"],
                  phone=changes.get("phone", decoy["phone"]), city=changes.get("city", decoy["city"]),
                  tier=changes.get("tier", decoy["tier"]), active=changes.get("active", decoy["active"]))
        self.perturb_actions(b, cfg, "edited_decoy", [(f"/customer/{decoy['id']}", dform)])
        if len(changes) > 1:
            k0 = list(changes)[0]
            part = dict(target, **{k0: changes[k0]})
            self.perturb_actions(b, cfg, "partial_update", [(f"/customer/{target['id']}", F(name=part["name"], email=part["email"], phone=part["phone"], city=part["city"], tier=part["tier"], active=part["active"]))])
        b.est_steps = 6 + 2 * len(changes)


# ============================================================================== todo

@register
class WebTodo(WebFamily):
    name = "web_todo"
    skills = ["web-app", "list-management"]
    clauses = [
        "in the task list, add \"{new}\" with {prio} priority, mark \"{done}\" as done, and delete \"{dele}\"",
        "update the to-do app: new task {new} ({prio} priority); {done} is finished; remove {dele}",
        "please do three things in the tasks page: create \"{new}\" (priority {prio}), complete \"{done}\", delete \"{dele}\"",
        "manage the to-do list — mark {done} done, delete {dele}, and add {new} as a {prio}-priority task",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        titles = list(dict.fromkeys(f"{rng.choice(['Draft', 'Review', 'Send', 'Update', 'Book', 'Call', 'Order', 'Plan'])} {v.one('term')}" for _ in range(9)))[:rng.randint(4, 7)]
        items = [{"id": i + 1, "title": t, "priority": rng.choice(["Normal", "High", "Low"]), "done": rng.random() < 0.2}
                 for i, t in enumerate(titles)]
        open_ = [x for x in items if not x["done"]] or items
        done_t = rng.choice(open_)
        dele = rng.choice([x for x in items if x is not done_t])
        new = f"{rng.choice(['Prepare', 'Collect', 'Confirm', 'Archive'])} {v.one('topic')}"
        prio = rng.choice(["High", "Low", "Normal"])
        cfg = self.start(b, {"site": "todo", "title": "Team Tasks", "color": "#00a300", "data": {"items": items, "heading": f"{v.one('dept')} tasks"}})
        b.say(new=new, prio=prio, done=done_t["title"], dele=dele["title"])
        acts = [("/add", F(title=new, priority=prio)), (f"/toggle/{done_t['id']}", {}), (f"/delete/{dele['id']}", {})]
        st = self.oracle_actions(b, cfg, acts)
        self.check(b, [eq(["summary"], st["summary"])])
        self.perturb_actions(b, cfg, "deleted_wrong", acts[:2] + [(f"/delete/{done_t['id']}", {})])
        self.perturb_actions(b, cfg, "wrong_priority", [("/add", F(title=new, priority="Normal" if prio != "Normal" else "High"))] + acts[1:])
        self.perturb_actions(b, cfg, "not_marked_done", [acts[0], acts[2]])
        b.est_steps = 7


# ============================================================================== booking

@register
class WebBooking(WebFamily):
    name = "web_booking"
    skills = ["form-filling", "reading-tables", "web"]
    clauses = [
        "book {slot} for {party} people under the name {name}{notes}",
        "make a reservation: {slot}, party of {party}, name {name}{notes}",
        "use the booking page to reserve {slot} for {party} guests (name: {name}){notes}",
        "reserve a table — {slot}, {party} people, booked as {name}{notes}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        days = rng.sample(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"], 4)
        month = rng.choice(["March", "April", "May", "June", "September", "October"])
        start = rng.randint(1, 20)
        dates = [f"{d} {start + i} {month}" for i, d in enumerate(days)]
        times = rng.choice([["12:00", "12:30", "13:00", "13:30", "14:00"], ["18:00", "18:30", "19:00", "19:30", "20:00", "20:30"]])
        full = {dt: rng.sample(times, rng.randint(1, len(times) - 2)) for dt in dates}
        date = rng.choice(dates)
        free = [t for t in times if t not in full[date]]
        mode = rng.choice(["exact", "earliest"])
        if mode == "exact":
            time = rng.choice(free)
            slot = f"{date} at {time}"
        else:
            time = free[0]
            slot = f"the earliest available time on {date}"
        party, name = rng.randint(1, 8), v.person()
        note = rng.choice(["", "Window seat please", "Birthday dinner", "One vegetarian"])
        cfg = self.start(b, {"site": "booking", "title": rng.choice(["Bistro " + v.one("city"), "The " + v.one("last") + " Kitchen"]),
                             "color": "#8a3324", "data": {"heading": "Reserve a table", "dates": dates, "times": times, "full": full}})
        b.say(slot=slot, party=party, name=name, notes=(f", with the note \"{note}\"" if note else ""))
        form = F(date=date, time=time, party=party, name=name, notes=note)
        self.oracle_actions(b, cfg, [("/book", form)])
        self.check(b, [eq(["last", "date"], date), eq(["last", "time"], time), eq(["last", "party"], party),
                       eq(["last", "name"], name), eq(["last", "notes"], note)])
        other = [t for t in free if t != time]
        if other:
            self.perturb_actions(b, cfg, "wrong_time", [("/book", F(date=date, time=other[-1], party=party, name=name, notes=note))])
        self.perturb_actions(b, cfg, "wrong_party", [("/book", F(date=date, time=time, party=party % 8 + 1, name=name, notes=note))])
        b.est_steps = 8


# ============================================================================== settings

@register
class WebSettings(WebFamily):
    name = "web_settings"
    skills = ["settings", "form-filling", "web"]
    clauses = [
        "in the account settings page, {changes}, then save",
        "change these account settings and save them: {changes}",
        "update my preferences on the site: {changes}",
        "adjust the web app settings — {changes} — and click save",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        schema = {"display_name": {"type": "text", "label": "Display name"},
                  "timezone": {"type": "select", "label": "Time zone", "options": ["UTC", "Europe/Berlin", "America/Chicago", "Asia/Tokyo", "Australia/Perth", "Africa/Nairobi"]},
                  "language": {"type": "select", "label": "Language", "options": ["English", "Deutsch", "Español", "Français", "Português"]},
                  "theme": {"type": "radio", "label": "Theme", "options": ["Light", "Dark", "System"]},
                  "page_size": {"type": "select", "label": "Items per page", "options": [10, 25, 50, 100], "int": True},
                  "digest": {"type": "select", "label": "Email digest", "options": ["Never", "Daily", "Weekly"]},
                  "email_notify": {"type": "checkbox", "label": "Email notifications"},
                  "sms_notify": {"type": "checkbox", "label": "SMS notifications"}}
        cur = {"display_name": v.person(), "timezone": rng.choice(schema["timezone"]["options"]),
               "language": "English", "theme": rng.choice(["Light", "System"]), "page_size": rng.choice([10, 25]),
               "digest": rng.choice(["Never", "Daily", "Weekly"]), "email_notify": rng.random() < 0.5, "sms_notify": rng.random() < 0.5}
        keys = rng.sample(list(schema), rng.randint(2, 4))
        new = dict(cur)
        desc = []
        for k in keys:
            sp = schema[k]
            if sp["type"] == "checkbox":
                new[k] = not cur[k]
                desc.append(("turn on " if new[k] else "turn off ") + sp["label"].lower())
            elif sp["type"] == "text":
                new[k] = v.person()
                desc.append(f"set the display name to {new[k]}")
            else:
                new[k] = rng.choice([o for o in sp["options"] if o != cur[k]])
                desc.append(f"set {sp['label'].lower()} to {new[k]}")
        cfg = self.start(b, {"site": "settings", "title": rng.choice(["Workspace", "MyAccount", v.one("company")]), "color": "#603cba",
                             "data": {"schema": schema, "settings": cur}}, path="/settings")
        b.say(changes=join_and(desc))

        def form(sv):
            return F(**{k: val for k, val in sv.items()})
        self.oracle_actions(b, cfg, [("/settings", form(new))])
        self.check(b, [eq(["settings"], new)])
        half = dict(cur, **{keys[0]: new[keys[0]]})
        self.perturb_actions(b, cfg, "only_first_change", [("/settings", form(half))])
        extra = dict(new, theme=[t for t in ["Light", "Dark", "System"] if t != new["theme"]][0])
        self.perturb_actions(b, cfg, "collateral_change", [("/settings", form(extra))])
        b.est_steps = 3 + 2 * len(keys)


# ============================================================================== blog / reading list

@register
class WebBlogSave(WebFamily):
    name = "web_blog_save"
    skills = ["navigation", "pagination", "web"]
    clauses = [
        "find the article {desc} and save it to the reading list",
        "add the post {desc} to my reading list",
        "browse the blog, locate {desc}, and click 'Save to reading list' on it",
        "save {desc} for later using the site's reading list",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        cats = rng.sample(["Food", "Outdoors", "Technology", "Hobbies", "Home", "Travel", "Science"], rng.randint(3, 5))
        subjects = rng.sample(v.items("article"), min(len(v.items("article")), rng.randint(14, 22)))
        posts = []
        for i, s in enumerate(subjects):
            title = rng.choice([f"A beginner's guide to {s}", f"Ten tips for {s}", f"What I learned from {s}", f"{s.capitalize()} on a budget",
                                f"Why {s} matters", f"Getting started with {s}"])
            posts.append({"slug": re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] + f"-{i}", "title": title,
                          "author": v.person(), "category": cats[i % len(cats)],
                          "body": f"This post covers {s}. " + " ".join(f"Point {k}: something useful." for k in range(1, 4))})
        target = rng.choice(posts)
        same_cat = [pp for pp in posts if pp["category"] == target["category"]]
        desc = rng.choice([f"\"{target['title']}\"", f"titled \"{target['title']}\" in the {target['category']} section",
                           f"by {target['author']} in the {target['category']} category"])
        cfg = self.start(b, {"site": "blog", "title": rng.choice(["The Weekly Notebook", "Field Notes", "Tinker Times"]),
                             "color": "#1d1d1d", "data": {"heading": "Latest writing", "posts": posts}})
        b.say(desc=desc)
        self.oracle_actions(b, cfg, [(f"/save/{target['slug']}", {})])
        self.check(b, [eq(["reading_list"], [target["slug"]])])
        wrong = next((pp for pp in same_cat if pp is not target), next(pp for pp in posts if pp is not target))
        self.perturb_actions(b, cfg, "wrong_post", [(f"/save/{wrong['slug']}", {})])
        self.perturb_actions(b, cfg, "extra_post", [(f"/save/{target['slug']}", {}), (f"/save/{wrong['slug']}", {})])
        b.est_steps = 5 + (same_cat.index(target) // 4)


# ============================================================================== survey

@register
class WebSurvey(WebFamily):
    name = "web_survey"
    skills = ["form-filling", "radio-buttons", "checkboxes"]
    clauses = [
        "fill out the survey with these answers and submit it: {answers}",
        "answer the questionnaire as follows, then submit — {answers}",
        "complete the feedback survey: {answers}",
        "submit the survey on the open page using {answers}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        bank = [("single", "How did you hear about us?", ["Friend", "Search engine", "Newsletter", "Event", "Other"]),
                ("single", "How often do you use the service?", ["Daily", "Weekly", "Monthly", "Rarely"]),
                ("scale", "How satisfied are you overall?", None), ("scale", "How easy was the checkout?", None),
                ("multi", "Which features do you use?", ["Reports", "Sharing", "Mobile app", "Calendar", "API"]),
                ("multi", "Which days suit you for training?", ["Mon", "Tue", "Wed", "Thu", "Fri"]),
                ("text", "Any other comments?", None), ("single", "Which plan are you on?", ["Free", "Plus", "Team"])]
        qs = rng.sample(bank, rng.randint(4, 6))
        questions, ans, desc = [], {}, []
        for i, (t, text, opts) in enumerate(qs):
            qid = f"q{i + 1}"
            questions.append({"id": qid, "type": t, "text": text, "options": opts})
            if t == "single":
                ans[qid] = rng.choice(opts)
                desc.append(f"\"{text}\" → {ans[qid]}")
            elif t == "scale":
                ans[qid] = rng.randint(1, 5)
                desc.append(f"\"{text}\" → {ans[qid]}")
            elif t == "multi":
                ans[qid] = sorted(rng.sample(opts, rng.randint(1, 3)))
                desc.append(f"\"{text}\" → {join_and(ans[qid])}")
            else:
                ans[qid] = rng.choice(["Keep up the good work", f"More {v.one('topic')} content please", "No comments"])
                desc.append(f"\"{text}\" → \"{ans[qid]}\"")
        cfg = self.start(b, {"site": "survey", "title": "Feedback", "color": "#00aba9", "data": {"heading": f"{v.one('company')} customer survey", "questions": questions}})
        b.say(answers="; ".join(desc))
        self.oracle_actions(b, cfg, [("/submit", F(**ans))])
        self.check(b, [eq(["last"], ans)])
        qm = next((q for q in questions if q["type"] == "multi"), None)
        if qm:
            bad = dict(ans, **{qm["id"]: sorted(set(ans[qm["id"]]) ^ {qm["options"][0]}) or [qm["options"][1]]})
            self.perturb_actions(b, cfg, "multi_wrong", [("/submit", F(**bad))])
        qs_ = next((q for q in questions if q["type"] == "scale"), None)
        if qs_:
            self.perturb_actions(b, cfg, "scale_off_by_one", [("/submit", F(**dict(ans, **{qs_["id"]: ans[qs_["id"]] % 5 + 1})))])
        b.est_steps = 3 + len(questions) + sum(len(a) for a in ans.values() if isinstance(a, list))


# ============================================================================== order lookup + verify

@register
class WebOrderLookup(WebFamily):
    name = "web_order_lookup"
    skills = ["search", "information-extraction", "form-filling"]
    clauses = [
        "look up {cust}'s order from {date} in the order history and enter its order number and total in the verification form",
        "find the order placed by {cust} on {date}; submit that order's number and total amount on the Verification page",
        "on this site, locate {cust}'s {date} order and fill the verification form with its order number and total",
        "verify an order: search the history for {cust} on {date}, then type the order number and the total into the form and submit",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        custs = v.people(rng.randint(8, 14))
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        orders = []
        base = rng.randint(40000, 90000)
        for i in range(rng.randint(30, 60)):
            orders.append({"Order No": f"#{base + i * 3}", "Customer": rng.choice(custs), "Date": f"{rng.randint(1, 28)} {rng.choice(months)} 2025",
                           "Total": f"{rng.uniform(10, 900):.2f}", "Status": rng.choice(["Shipped", "Delivered", "Processing", "Returned"])})
        target = rng.choice(orders)
        dup = [o for o in orders if o["Customer"] == target["Customer"] and o["Date"] == target["Date"]]
        if len(dup) > 1:
            for o in dup[1:]:
                o["Date"] = o["Date"].replace("2025", "2024")
        same = [o for o in orders if o["Customer"] == target["Customer"] and o is not target]
        if not same:
            extra = dict(target, **{"Order No": f"#{base + 999}", "Date": "1 Dec 2024", "Total": f"{rng.uniform(10, 900):.2f}"})
            orders.insert(rng.randrange(len(orders)), extra)
            same = [extra]
        cfg = self.start(b, {"site": "verify", "title": "Order Desk", "color": "#2b5797",
                             "data": {"heading": "Order desk", "orders": orders, "order_cols": ["Order No", "Customer", "Date", "Total", "Status"],
                                      "verify_fields": ["order_no", "total"], "verify_labels": ["Order number", "Order total"]},
                             "nav": [("Orders", "/orders"), ("Verify", "/verify")]}, path="/orders")
        b.say(cust=target["Customer"], date=target["Date"])
        self.oracle_actions(b, cfg, [("/verify", F(order_no=target["Order No"], total=target["Total"]))])
        self.check(b, [{"key": ["last", "order_no"], "method": "re", "ref": "^#?" + re.escape(target["Order No"].lstrip("#")) + "$"},
                       {"key": ["last", "total"], "method": "re", "ref": r"^\$?" + re.escape(target["Total"]) + "0*$"}])
        o2 = same[0]
        self.perturb_actions(b, cfg, "other_order_same_customer", [("/verify", F(order_no=o2["Order No"], total=o2["Total"]))])
        self.perturb_actions(b, cfg, "total_wrong", [("/verify", F(order_no=target["Order No"], total=o2["Total"]))])
        b.est_steps = 9


# ============================================================================== login + profile

@register
class WebLoginProfile(WebFamily):
    name = "web_login_profile"
    skills = ["login", "form-filling", "web"]
    clauses = [
        "sign in to the site as {user} (password {pw}) and change the display name to {dn} and the time zone to {tz}",
        "log into the local test site with username {user} and password {pw}; on the profile page set display name {dn} and time zone {tz}",
        "using the test account {user} / {pw}, update the profile: display name {dn}, time zone {tz}",
        "sign in ({user}, password {pw}) and edit the profile so the display name is {dn} and the time zone is {tz}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        tzs = ["UTC", "Europe/Lisbon", "America/Denver", "Asia/Seoul", "Pacific/Auckland", "Europe/Warsaw"]
        users = []
        for _ in range(3):
            f = v.one("first").lower()
            users.append({"username": f"{f}{rng.randint(1, 99)}", "password": f"test-{rng.randint(1000, 9999)}",
                          "display_name": f.capitalize(), "email": f"{f}@{rng.choice(DOMAINS)}", "timezone": rng.choice(tzs)})
        u = rng.choice(users)
        dn = v.person()
        tz = rng.choice([t for t in tzs if t != u["timezone"]])
        cfg = self.start(b, {"site": "login", "title": "Members Area (local test site)", "color": "#444",
                             "data": {"users": users, "timezones": tzs}}, path="/login")
        b.say(user=u["username"], pw=u["password"], dn=dn, tz=tz)
        acts = [("/login", F(username=u["username"], password=u["password"])), ("/profile", F(display_name=dn, email=u["email"], timezone=tz))]
        self.oracle_actions(b, cfg, acts)
        self.check(b, [eq(["profiles", u["username"], "display_name"], dn), eq(["profiles", u["username"], "timezone"], tz),
                       eq(["profiles", u["username"], "email"], u["email"])])
        self.perturb_actions(b, cfg, "logged_in_only", acts[:1])
        self.perturb_actions(b, cfg, "timezone_unchanged", [acts[0], ("/profile", F(display_name=dn, email=u["email"], timezone=u["timezone"]))])
        b.est_steps = 9


# ============================================================================== Chrome bookmarks

def bookmarks_json(urls: List[Tuple[str, str]]) -> str:
    kids = [{"date_added": "13300000000000000", "guid": f"00000000-0000-4000-8000-{i:012d}", "id": str(10 + i), "name": t,
             "type": "url", "url": u} for i, (t, u) in enumerate(urls)]
    return json.dumps({"roots": {"bookmark_bar": {"children": kids, "date_added": "13300000000000000", "date_modified": "0",
                                                  "guid": "0bc5d13f-2cba-5d74-951f-3f233fe6c908", "id": "1", "name": "Bookmarks bar", "type": "folder"},
                                 "other": {"children": [], "date_added": "13300000000000000", "date_modified": "0",
                                           "guid": "82b081ec-3dd3-529c-8475-ab6c344590dd", "id": "2", "name": "Other bookmarks", "type": "folder"},
                                 "synced": {"children": [], "date_added": "13300000000000000", "date_modified": "0",
                                            "guid": "4cf2e351-0e85-532b-bb37-df045d8f8d0f", "id": "3", "name": "Mobile bookmarks", "type": "folder"}},
                       "version": 1}, indent=3)


def static_site(b: Builder, n_pages: int, kind: str):
    rng, v = b.rng, b.v
    pages = {}
    if kind == "docs":
        prod = v.one("project")
        sections = rng.sample(["Installation", "Configuration", "Authentication", "Backups", "Logging", "Networking", "Upgrades",
                               "Troubleshooting", "Permissions", "Scheduling", "Exports", "Monitoring", "Plugins", "Quotas"], n_pages)
        slugs = {s: "/docs/" + s.lower() for s in sections}
        nav = "<nav class='side'>" + "".join(f"<a href='{slugs[s]}'>{s}</a>" for s in sections) + "</nav>"
        pages["/"] = {"title": f"{prod} documentation", "html": f"<h2>{prod} documentation</h2><p>Pick a topic:</p>{nav}"}
        for s in sections:
            pages[slugs[s]] = {"title": s, "html": f"<h2>{s}</h2><p>This page explains {s.lower()} for {prod}.</p><p><a href='/'>Back to index</a></p>"}
        return pages, slugs, f"{prod} documentation"
    raise ValueError(kind)


@register
class ChromeBookmarkPages(WebFamily):
    name = "chrome_bookmark_pages"
    skills = ["browser-features", "bookmarks", "navigation"]
    vm_oracle_kind = "file"
    clauses = [
        "bookmark the {pages} pages of the documentation site on the bookmarks bar",
        "add bookmarks for {pages} (from the docs site) to Chrome's bookmarks bar",
        "put the docs pages {pages} on the bookmarks bar",
        "save {pages} from the open documentation as bookmarks in the bookmarks bar",
    ]

    def build(self, p, b):
        rng = b.rng
        pages, slugs, title = static_site(b, rng.randint(6, 9), "docs")
        pick = rng.sample(list(slugs), rng.randint(2, 3))
        b.put(BOOKMARKS, bookmarks_json([]))
        self.start(b, {"site": "static", "title": title, "color": "#2b5797", "data": {"pages": pages}})
        b.say(pages=join_and([f"\"{x}\"" for x in pick]))
        urls = [URL + slugs[x] for x in pick]
        b.oracle(BOOKMARKS, bookmarks_json([(x, URL + slugs[x]) for x in pick]))
        b.evaluator = {"postconfig": [{"type": "sleep", "parameters": {"seconds": 3}}], "func": "is_expected_bookmarks",
                       "result": {"type": "bookmarks"}, "expected": rule({"type": "bookmark_bar_websites_urls", "urls": urls})}
        b.vm_oracle = [{"type": "execute", "parameters": {"command": ["pkill", "-f", "google-chrome"], "shell": False}},
                       {"type": "sleep", "parameters": {"seconds": 2}},
                       {"type": "upload_file", "parameters": {"files": [{"local_path": b.oracle_changes[BOOKMARKS], "path": BOOKMARKS}]}},
                       {"type": "launch", "parameters": {"command": ["google-chrome", "--remote-debugging-port=1337", URL + "/"], "shell": False}},
                       {"type": "sleep", "parameters": {"seconds": 3}}]
        other = [x for x in slugs if x not in pick][0]
        b.perturb("one_missing", {BOOKMARKS: bookmarks_json([(x, URL + slugs[x]) for x in pick[:-1]])})
        b.perturb("extra_bookmark", {BOOKMARKS: bookmarks_json([(x, URL + slugs[x]) for x in pick + [other]])})
        b.est_steps = 3 * len(pick) + 1


@register
class ChromeNavigateDocs(WebFamily):
    name = "chrome_navigate_docs"
    skills = ["navigation", "web"]
    vm_oracle_kind = "gui"
    clauses = [
        "open the documentation page about {topic} and leave it open",
        "navigate to the {topic} page of the docs",
        "in the documentation site, go to the section on {topic}",
        "show me the {topic} documentation page in the browser",
    ]

    def build(self, p, b):
        pages, slugs, title = static_site(b, b.rng.randint(6, 12), "docs")
        topic = b.rng.choice(list(slugs))
        self.start(b, {"site": "static", "title": title, "color": "#2b5797", "data": {"pages": pages}})
        b.say(topic=topic.lower())
        key = VIRTUAL_PREFIX + "chrome_active_url"
        b.put(key, URL + "/", upload=False)
        b.oracle(key, URL + slugs[topic])
        b.evaluator = {"func": "is_expected_active_tab", "result": {"type": "active_tab_info", "goto_prefix": "http://"},
                       "expected": rule({"type": "url", "url": URL + slugs[topic]})}
        # GUI oracle. The pre-oracle evaluate opens/closes a CDP page, which can leave the
        # Chrome window unfocused (VM run1: oracle scored 0), so focus it first, click into the
        # page, and drop any inline autocompletion before Enter.
        b.vm_oracle = [{"type": "activate_window", "parameters": {"window_name": "Google Chrome", "strict": False}},
                       {"type": "sleep", "parameters": {"seconds": 1}},
                       {"type": "execute", "parameters": {"command": ["python", "-c",
                        "import pyautogui,time; w,h=pyautogui.size(); pyautogui.click(w//2, h//2); time.sleep(0.5); "
                        "pyautogui.hotkey('ctrl','l'); time.sleep(0.5); pyautogui.typewrite(%r, interval=0.02); "
                        "pyautogui.press('delete'); pyautogui.press('enter'); time.sleep(3)" % (URL + slugs[topic])],
                        "shell": False}}]
        other = b.rng.choice([s for s in slugs if s != topic])
        b.perturb("wrong_page", {key: URL + slugs[other]})
        b.perturb("index_page", {key: URL + "/"})
        b.est_steps = 3
