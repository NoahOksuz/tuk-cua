"""Thunderbird families on a generated profile (launched with -profile, so no dependency on
the OSWorld profile tarball). HIGHEST-RISK family group: the profile layout has not been run
in the VM yet; see the hand-back notes."""
from __future__ import annotations

import email.utils
import json
import sqlite3
import tempfile
import os

from ..core import HOME, Builder, Family, register, rule, vm_file, vm_oracle_upload
from ..grammar import join_and
from ..vocab import DAYS, DOMAINS, EMAIL_SUBJ

PROFILE = HOME + "/.thunderbird/cua22.default"
ACCT_DIR = PROFILE + "/Mail/127.0.0.1"
OWNER_USER = "alex"
FOLDER_URI = "mailbox://alex@127.0.0.1/"


def prefs_js(owner_name: str, owner_email: str) -> str:
    p = {
        "mail.account.account1.server": "server1", "mail.account.account1.identities": "id1",
        "mail.account.account2.server": "server2",
        "mail.accountmanager.accounts": "account1,account2", "mail.accountmanager.defaultaccount": "account1",
        "mail.accountmanager.localfoldersserver": "server2",
        "mail.identity.id1.fullName": owner_name, "mail.identity.id1.useremail": owner_email, "mail.identity.id1.valid": True,
        "mail.identity.id1.draft_folder": FOLDER_URI + "Drafts", "mail.identity.id1.fcc_folder": FOLDER_URI + "Sent",
        "mail.server.server1.hostname": "127.0.0.1", "mail.server.server1.type": "pop3", "mail.server.server1.port": 1110,
        "mail.server.server1.userName": OWNER_USER, "mail.server.server1.name": owner_email,
        "mail.server.server1.directory-rel": "[ProfD]Mail/127.0.0.1", "mail.server.server1.login_at_startup": False,
        "mail.server.server1.check_new_mail": False, "mail.server.server1.download_on_biff": False,
        "mail.server.server2.hostname": "Local Folders", "mail.server.server2.name": "Local Folders",
        "mail.server.server2.type": "none", "mail.server.server2.userName": "nobody",
        "mail.server.server2.directory-rel": "[ProfD]Mail/Local Folders",
        "mail.shell.checkDefaultClient": False, "mailnews.start_page.enabled": False, "mail.rights.version": 1,
        "mail.provider.enabled": False, "mail.startup.enabledMailCheckOnce": True, "app.update.auto": False,
        "datareporting.policy.dataSubmissionPolicyBypassNotification": True, "mail.spam.manualMark": False,
        "browser.aboutConfig.showWarning": False, "mail.biff.play_sound": False, "mail.biff.show_alert": False,
        "mail.tabs.drawInTitlebar": True, "toolkit.telemetry.reportingpolicy.firstRun": False,
        # first-run / post-update pages: P0 showed Thunderbird opening a help/donation page in the
        # default browser (Chrome) on start, which covered the Thunderbird window
        "mailnews.start_page_override.mstone": "ignore", "browser.startup.homepage_override.mstone": "ignore",
        "app.donation.eoy.version.viewed": 999, "mail.inappnotifications.enabled": False,
        "app.update.enabled": False, "mail.shell.checkDefaultMail": False, "mail.spotlight.firstRunDone": True,
        "mail.winsearch.firstRunDone": True, "mailnews.oauth.useExternalBrowser": False,
    }
    return "".join(f'user_pref("{k}", {json.dumps(v)});\n' for k, v in p.items())


def mbox(messages) -> bytes:
    out = []
    for m in messages:
        out.append(f"From - {m['date_mbox']}\nX-Mozilla-Status: 0001\nX-Mozilla-Status2: 00000000\n"
                   f"Date: {m['date']}\nFrom: {m['from_name']} <{m['from']}>\nTo: {m['to']}\nSubject: {m['subject']}\n"
                   f"Message-ID: <{m['id']}@cua22.test>\nMIME-Version: 1.0\nContent-Type: text/plain; charset=UTF-8\n\n{m['body']}\n\n")
    return "".join(out).encode()


# Graceful shutdown before the checker reads Thunderbird's files. Thunderbird writes some state
# only when a window closes or the app quits: msgFilterRules.dat is rewritten when the Message
# Filters window closes (P0: four correct filters were never on disk because the agent left that
# window open), address books live in SQLite WAL files until checkpoint, folder moves are
# compacted on exit. So: close every Thunderbird window (dialogs first, main window last, via the
# window manager = same as clicking X), then wait for the process to exit. No kill.
TB_CLOSE = (
    "import subprocess,time\n"
    "def wins():\n"
    "    out=subprocess.run(['wmctrl','-lx'],capture_output=True,text=True).stdout.splitlines()\n"
    "    ws=[l.split(None,4) for l in out]\n"
    "    return [w for w in ws if len(w)>2 and 'thunderbird' in w[2].lower()]\n"
    "for _ in range(4):\n"
    "    ws=wins()\n"
    "    if not ws: break\n"
    "    ws.sort(key=lambda w: 'Mozilla Thunderbird' in (w[4] if len(w)>4 else ''))\n"
    "    for w in ws:\n"
    "        subprocess.run(['wmctrl','-i','-c',w[0]]); time.sleep(1.5)\n"
    "    time.sleep(2)\n"
    "for _ in range(25):\n"
    "    if subprocess.run(['pgrep','-x','thunderbird'],capture_output=True).returncode!=0: break\n"
    "    time.sleep(1)\n"
    "time.sleep(1)\n")


def tb_close_post():
    return [{"type": "execute", "parameters": {"command": ["python", "-c", TB_CLOSE], "shell": False}},
            {"type": "sleep", "parameters": {"seconds": 1}}]


TB_FOLDERS = ["Receipts", "Vendors", "Projects", "Follow-up", "Clients", "Suppliers"]  # not "Archive": clashes with TB's Archive button


def move_eval(inbox: str, folder: str, keep, moved, post) -> dict:
    """Destination may be a top-level folder of the account or (if the agent created it inside
    the Inbox) Inbox.sbd/<folder>; both are accepted."""
    alts = [f"{ACCT_DIR}/{folder}", f"{ACCT_DIR}/Inbox.sbd/{folder}"]
    exp = rule({"folders": [{"subjects": [m["subject"] for m in keep]}, {"subjects": [m["subject"] for m in moved]}]})
    return {"postconfig": post, "func": ["cua22_mbox_check"] * len(alts), "conj": "or",
            "result": [{"type": "vm_file", "path": [inbox, d], "dest": [f"tb_inbox{i}", f"tb_dest{i}"], "multi": True, "gives": [0, 1]}
                       for i, d in enumerate(alts)],
            "expected": [exp] * len(alts)}


def filter_eval(fname, folder, cond, post, alt_conds=()) -> dict:
    """The filter may be stored on the mail account or on Local Folders; both files are read.
    alt_conds: other accepted condition strings (e.g. "from,is" next to "from,contains" when the instruction
    does not name the operator); every (file, condition) pair is one alternative, joined with conj "or"."""
    files = [ACCT_DIR + "/msgFilterRules.dat", PROFILE + "/Mail/Local Folders/msgFilterRules.dat"]
    pairs = [(c, i, f) for c in [cond, *alt_conds] for i, f in enumerate(files)]
    exps = [rule({"expect": [{"name": fname, "enabled": "yes", "action": "Move to folder",
                              "actionValue": f"{FOLDER_URI}{folder}", "condition": [c]}]}) for c, _, _ in pairs]
    return {"postconfig": post, "func": ["check_thunderbird_filter"] * len(pairs), "conj": "or",
            "result": [vm_file(f, dest=f"filters{k}.dat") for k, (_, i, f) in enumerate(pairs)], "expected": exps}


class TbFamily(Family):
    domain = "thunderbird"
    apps = ["thunderbird"]
    vm_oracle_kind = "file"
    notes = "generated profile, untested in VM"

    def mailbox(self, b: Builder, n=None):
        rng, v = b.rng, b.v
        owner = v.person()
        owner_email = f"{owner.split()[0].lower()}@{rng.choice(DOMAINS)}"
        senders = []
        for _ in range(rng.randint(4, 6)):
            nm = v.person()
            senders.append((nm, f"{nm.split()[0].lower()}.{nm.split()[1].lower()}@{rng.choice(['shop.test', 'vendor.example', 'partner.test', 'mail.test'])}"))
        msgs = []
        used = set()
        for i in range(n or rng.randint(8, 14)):
            nm, addr = rng.choice(senders)
            subj = rng.choice(EMAIL_SUBJ).format(n=rng.randint(1000, 9999), day=rng.choice(DAYS), topic=v.one("topic"))
            while subj in used:
                subj += f" ({rng.randint(2, 9)})"
            used.add(subj)
            day = rng.randint(1, 28)
            msgs.append({"from_name": nm, "from": addr, "to": owner_email, "subject": subj, "id": f"m{b.task_id[:8]}{i}",
                         "date": f"Mon, {day:02d} Sep 2025 {rng.randint(8, 18):02d}:{rng.randint(0, 59):02d}:00 +0000",
                         "date_mbox": f"Mon Sep {day:2d} 10:00:00 2025",
                         "body": f"Hi {owner.split()[0]},\n\n{v.one('topic').capitalize()} details attached.\n\n{nm}"})
        return owner, owner_email, senders, msgs

    def setup(self, b: Builder, owner, owner_email, msgs, folders=()):
        b.put(HOME + "/.thunderbird/profiles.ini",
              "[Profile0]\nName=cua22\nIsRelative=1\nPath=cua22.default\nDefault=1\n\n[General]\nStartWithLastProfile=1\nVersion=2\n")
        b.put(PROFILE + "/prefs.js", prefs_js(owner, owner_email))
        b.put(ACCT_DIR + "/Inbox", mbox(msgs))
        for f in ("Drafts", "Sent", "Trash") + tuple(folders):
            b.put(f"{ACCT_DIR}/{f}", b"")
        b.put(PROFILE + "/Mail/Local Folders/Trash", b"")
        b.launch(["thunderbird", "-profile", PROFILE])
        b.sleep(8)

    def close_post(self):
        return tb_close_post()


@register
class TbMoveMessages(TbFamily):
    name = "thunderbird_move_messages"
    skills = ["email", "folders", "multi-select"]
    ext_metrics = True
    clauses = [
        "move all emails from {sender} in the Inbox to the {folder} folder{create}",
        "file every message sent by {sender} into the folder {folder}{create}",
        "put the Inbox messages from {sender} into the folder {folder}{create}",
        "clean up the Inbox: everything from {sender} belongs in the {folder} folder{create}",
    ]

    def build(self, p, b):
        owner, oe, senders, msgs = self.mailbox(b)
        nm, addr = b.rng.choice(sorted({(m["from_name"], m["from"]) for m in msgs}))
        folder = b.rng.choice(TB_FOLDERS)
        exists = b.rng.random() < 0.5
        self.setup(b, owner, oe, msgs, folders=(folder,) if exists else ())
        create = "" if exists else " (create the folder at the top level of the account, next to Inbox, if it does not exist)"
        b.say(sender=b.rng.choice([nm, addr]), folder=folder, create=create)
        moved = [m for m in msgs if m["from"] == addr]
        keep = [m for m in msgs if m["from"] != addr]
        inbox, dest = ACCT_DIR + "/Inbox", f"{ACCT_DIR}/{folder}"
        b.oracle(inbox, mbox(keep))
        b.oracle(dest, mbox(moved))
        b.evaluator = move_eval(inbox, folder, keep, moved, self.close_post())
        vm_oracle_upload(b, kill="thunderbird")
        b.vm_oracle.append({"type": "launch", "parameters": {"command": ["thunderbird", "-profile", PROFILE], "shell": False}})
        b.vm_oracle.append({"type": "sleep", "parameters": {"seconds": 8}})
        b.perturb("copied_not_moved", {dest: mbox(moved)})
        if len(moved) > 1:
            b.perturb("one_left", {inbox: mbox(keep + moved[:1]), dest: mbox(moved[1:])})
        b.alt("folder_created_inside_inbox", {inbox: mbox(keep), dest: None, f"{ACCT_DIR}/Inbox.sbd/{folder}": mbox(moved)})
        b.est_steps = 4 + len(moved) + (0 if exists else 4)


@register
class TbCreateFilter(TbFamily):
    name = "thunderbird_create_filter"
    skills = ["email", "filters", "dialogs"]
    clauses = [
        "for the account {acct}, create a message filter named \"{fname}\" that moves messages whose {field} contains \"{value}\" to the {folder} folder",
        "set up a Thunderbird filter named \"{fname}\" on the {acct} account: if the {field} contains {value}, move the message to {folder}",
        "add a mail filter called \"{fname}\" to the {acct} account which files emails with {value} in the {field} into {folder}",
        "I want incoming mail for {acct} with \"{value}\" in the {field} to land in {folder}; make a filter named \"{fname}\" for it",
    ]

    def build(self, p, b):
        owner, oe, senders, msgs = self.mailbox(b)
        folder = b.rng.choice(["Receipts", "Vendors", "Newsletters", "Updates", "Billing"])
        field, value = b.rng.choice([("subject", b.rng.choice(["invoice", "agenda", "shipping", "reminder", "update"])),
                                     ("sender", b.rng.choice([s[1] for s in senders]))])
        fname = b.rng.choice([f"{folder} rule", f"Sort {value.split('@')[0]}", f"To {folder}", f"{field.capitalize()} filter"])
        self.setup(b, owner, oe, msgs, folders=(folder,))
        b.say(fname=fname, field=field, value=value, folder=folder, acct=oe)
        key = "from" if field == "sender" else "subject"
        rules_file = ACCT_DIR + "/msgFilterRules.dat"
        cond = f"AND ({key},contains,{value})"
        dat = (f'version="9"\nlogging="no"\nname="{fname}"\nenabled="yes"\ntype="17"\naction="Move to folder"\n'
               f'actionValue="{FOLDER_URI}{folder}"\ncondition="{cond}"\n')
        b.oracle(rules_file, dat)
        b.evaluator = filter_eval(fname, folder, cond, self.close_post())
        vm_oracle_upload(b, kill="thunderbird")
        b.perturb("wrong_folder", {rules_file: dat.replace(f"/{folder}\"", "/Trash\"")})
        b.perturb("disabled", {rules_file: dat.replace('enabled="yes"', 'enabled="no"')})
        b.perturb("wrong_field", {rules_file: dat.replace(f"({key},", "(body,")})
        b.alt("stored_on_local_folders", {rules_file: None, PROFILE + "/Mail/Local Folders/msgFilterRules.dat": dat})
        b.est_steps = 12


def abook_sqlite(cards) -> bytes:
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    os.unlink(path)
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE properties (card TEXT, name TEXT, value TEXT);"
                      "CREATE TABLE lists (uid TEXT PRIMARY KEY, name TEXT, nickName TEXT, description TEXT);"
                      "CREATE TABLE list_cards (list TEXT, card TEXT, PRIMARY KEY(list, card));")
    for i, (first, last, mail) in enumerate(cards):
        uid = f"card-{i}"
        vcard = f"BEGIN:VCARD\r\nVERSION:4.0\r\nN:{last};{first};;;\r\nFN:{first} {last}\r\nEMAIL;PREF=1:{mail}\r\nEND:VCARD\r\n"
        for k, v in (("_vCard", vcard), ("DisplayName", f"{first} {last}"), ("FirstName", first), ("LastName", last), ("PrimaryEmail", mail)):
            con.execute("INSERT INTO properties VALUES (?,?,?)", (uid, k, v))
    con.commit()
    con.close()
    data = open(path, "rb").read()
    os.unlink(path)
    return data


@register
class TbAddContact(TbFamily):
    name = "thunderbird_add_contact"
    skills = ["address-book", "form-filling"]
    ext_metrics = True
    clauses = [
        "add {name} ({email}) to the Personal Address Book",
        "create a new contact in Thunderbird's Personal Address Book: first name {first}, last name {last}, email {email}",
        "save {name} with the address {email} as a contact in the Personal Address Book",
        "put {email} in Thunderbird's Personal Address Book under the name {name}",
    ]

    def build(self, p, b):
        owner, oe, senders, msgs = self.mailbox(b, n=b.rng.randint(4, 7))
        first, last = b.v.one("first"), b.v.one("last")
        mail = f"{first.lower()}.{last.lower()}@{b.rng.choice(DOMAINS)}"
        # No pre-seeded abook.sqlite: P0 showed Thunderbird did not load the generated file (the
        # Personal Address Book was missing from the sidebar, so the agent could only use Collected
        # Addresses). Thunderbird creates its own book; the checker reads both books (+ WAL files).
        self.setup(b, owner, oe, msgs)
        ab, hist = PROFILE + "/abook.sqlite", PROFILE + "/history.sqlite"
        b.say(name=f"{first} {last}", first=first, last=last, email=mail)
        b.oracle(ab, abook_sqlite([(first, last, mail)]))
        files = [ab, ab + "-wal", hist, hist + "-wal"]
        b.evaluator = {"postconfig": self.close_post(), "func": "cua22_tb_contact",
                       "result": {"type": "vm_file", "path": files, "dest": ["abook.sqlite", "abook.sqlite-wal", "history.sqlite", "history.sqlite-wal"],
                                  "multi": True, "gives": [0, 1, 2, 3]},
                       "expected": rule({"email": mail, "first": first, "last": last})}
        vm_oracle_upload(b, kill="thunderbird")
        b.perturb("email_typo", {ab: abook_sqlite([(first, last, mail.replace(".", "", 1))])})
        b.perturb("wrong_name", {ab: abook_sqlite([(last + "x", first + "x", mail)])})
        b.alt("in_collected_addresses", {hist: abook_sqlite([(first, last, mail)])})
        b.est_steps = 8
