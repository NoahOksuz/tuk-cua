"""P3 pair families (generator p3, 2026-12-08): HARD feasible tasks paired with infeasible counterparts.

Motivation (research/m1_failure_categories.md, category level only): after SFT-v1 the student cannot tell "I did not
find it" from "it does not exist". So every seed builds one scenario in which the feasible member *sounds* like it may
be impossible but is not -- the option lives in a second-level settings page or under another name, needs a keyboard
shortcut, a right-click menu, an extension page, an export dialog, a second app, or a tool that must be installed
first, or needs a judgement call / the closest available control -- and an infeasible member that asks for a
neighbouring feature that truly does not exist in the VM's versions (Chrome 130, Thunderbird 115.6, LibreOffice 7.3,
GIMP 2.10.30, VS Code 1.85), so a correct refusal rests on concrete evidence (an empty settings search, a file-type
list without that format, a destination list without that device, a --help without that option).

Pairing: same builder conventions as families/infeasible.py (gen_pair: variant "infeasible" | "twin"; the twin is
the hard feasible task). Each family has TRAIN scenarios (split train) and PROBE scenarios that only ever appear in
the template-held-out probe h5c (split dev_infeasible, meta probe=h5c, eval_only) -- a probe scenario's feature,
checker target and instruction templates are used by no training family.

Designed from general knowledge of the apps; no OSWorld task was read. The contamination guard checks the output.
"""
from __future__ import annotations

import io
import json
import os
import tarfile
import zipfile
from typing import Any, Dict, List

from ..core import HOME, Builder, local_file, lo_save_postconfig, lo_window, register, rule, vm_file, \
    vm_oracle_lo_roundtrip, vm_oracle_upload
from ..datasets import make_table
from ..files import csv_bytes, docx_bytes, docx_load, docx_save, pptx_bytes, pptx_load, pptx_save, sentence, \
    synth_image, xlsx_bytes
from ..grammar import join_and
from ..vocab import DOMAINS, STREETS
from .desktop import CodeFamily, GimpFamily
from .infeasible import InfeasFamily
from .office import ImpressFamily, WriterFamily, _tiny_pdf
from .thunderbird import ACCT_DIR, PROFILE, TbFamily, mbox, prefs_js, tb_close_post
from .web import URL, WebFamily, static_site

# ============================================================================ shared: Chrome profile files

CHROME_DIR = HOME + "/.config/google-chrome"
PREFS = CHROME_DIR + "/Default/Preferences"
SECURE = CHROME_DIR + "/Default/Secure Preferences"
LSTATE = CHROME_DIR + "/Local State"
CDICT = CHROME_DIR + "/Default/Custom Dictionary.txt"
CHROME_FILES = [PREFS, SECURE, LSTATE, CDICT]
F_PREFS, F_SECURE, F_LSTATE, F_CDICT = 0, 1, 2, 3

# Chrome writes Preferences / Local State on a timer and at exit. Close every Chrome window through the window
# manager (= clicking X), wait for the process to exit, then SIGTERM (Chrome shuts down cleanly on TERM). No KILL.
CHROME_CLOSE = (
    "import subprocess,time\n"
    "def alive():\n"
    "    return subprocess.run(['pgrep','-x','chrome'],capture_output=True).returncode==0\n"
    "for _ in range(3):\n"
    "    out=subprocess.run(['wmctrl','-lx'],capture_output=True,text=True).stdout.splitlines()\n"
    "    ws=[l.split(None,4) for l in out]\n"
    "    ws=[w for w in ws if len(w)>2 and 'chrome' in w[2].lower()]\n"
    "    if not ws: break\n"
    "    for w in ws:\n"
    "        subprocess.run(['wmctrl','-i','-c',w[0]]); time.sleep(1)\n"
    "    time.sleep(2)\n"
    "for _ in range(15):\n"
    "    if not alive(): break\n"
    "    time.sleep(1)\n"
    "if alive():\n"
    "    subprocess.run(['pkill','-TERM','-x','chrome'])\n"
    "    for _ in range(15):\n"
    "        if not alive(): break\n"
    "        time.sleep(1)\n"
    "time.sleep(1)\n")

# VM oracle for profile files: close Chrome, then set JSON paths / append text lines in place (the VM's own profile
# is kept; only the given keys change). argv[1] = [{"file": p, "sets": [[path, value], ...]} | {"file": p, "lines": [...]}]
PREF_PATCH = CHROME_CLOSE + (
    "import json,sys,os\n"
    "for f in json.loads(sys.argv[1]):\n"
    "    p=f['file']\n"
    "    if 'lines' in f:\n"
    "        os.makedirs(os.path.dirname(p),exist_ok=True)\n"
    "        with open(p,'a') as fh: fh.write(''.join(l+'\\n' for l in f['lines']))\n"
    "        continue\n"
    "    d=json.load(open(p)) if os.path.exists(p) else {}\n"
    "    for path,v in f['sets']:\n"
    "        cur=d\n"
    "        for k in path[:-1]:\n"
    "            if not isinstance(cur.get(k),dict): cur[k]={}\n"
    "            cur=cur[k]\n"
    "        cur[path[-1]]=v\n"
    "    json.dump(d,open(p,'w'))\n")


def chrome_close_post():
    return [{"type": "execute", "parameters": {"command": ["python3", "-c", CHROME_CLOSE], "shell": False}},
            {"type": "sleep", "parameters": {"seconds": 1}}]


def _nest(sets) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    for path, v in sets:
        cur = d
        for k in path[:-1]:
            cur = cur.setdefault(k, {})
        cur[path[-1]] = v
    return d


def prefs_eval(files: List[str], checks: List[Dict[str, Any]], post) -> Dict[str, Any]:
    return {"postconfig": post, "func": "cua22_prefs_check",
            "result": {"type": "vm_file", "path": list(files), "dest": [f"p3pref{i}_{os.path.basename(f).replace(' ', '_')}"
                                                                         for i, f in enumerate(files)],
                       "multi": True, "gives": list(range(len(files)))},
            "expected": rule({"checks": checks})}


def C(path, op, ref=None, file=F_PREFS):
    return {"file": file, "path": path, "op": op, "ref": ref}


def _pdf(lines, landscape=False) -> bytes:
    data = _tiny_pdf(lines)
    return data.replace(b"/MediaBox [0 0 612 792]", b"/MediaBox [0 0 792 612]") if landscape else data


# ============================================================================ instruction rendering

_KEEP_CAP = ("Chrome", "Thunderbird", "GIMP", "VS", "Writer", "Impress", "LibreOffice", "Firefox", "Adobe", "Apple",
             "Kindle", "Outlook", "Photoshop", "Windows", "JavaScript", "Markdown", "Python", "Do", "PDF", "I")
_VERBS = ("Have", "Make", "Let", "Turn", "Set", "Show", "Stop", "Keep", "Use", "Open", "Give", "Send", "Get", "Put",
          "Save", "Print", "Export", "Install", "Allow", "Block", "Enable", "Disable", "Add", "Copy", "Change", "Switch")
_TAILS = ["", "", " Thanks.", " Can you take care of it?", " Please."]


def say(b: Builder, clauses: List[str], holdout: bool = False, **slots) -> str:
    """Statement-style rendering for P3 templates (they are full sentences, often not imperatives, so the shared
    politeness frames of grammar.render do not fit). holdout=True: the last template is reserved for the dev split.
    Sentence starts are capitalised; slot values lose a trailing period and an initial capital that is not a name."""
    import re
    from .. import grammar
    if holdout and len(clauses) > 1:
        clauses = clauses[-1:] if b.split == "dev" else clauses[:-1]
    t = b.rng.choice(clauses)
    sl = {}
    for k, v in slots.items():
        if isinstance(v, str):
            lead = " " if v[:1] == " " else ""     # a deliberate leading space joins the slot to the previous word
            v = v.strip()
            if v.endswith(".") and not v.endswith("..."):
                v = v[:-1]
            ws = v.split(" ")
            w, w2 = ws[0], (ws[1] if len(ws) > 1 else "")
            name_like = w2[:1].isupper() and w not in _VERBS   # "Fiona Delgado" (but not "Have Chrome ...")
            if (v[:1].isupper() and w not in _KEEP_CAP and not w.startswith(("/", "~")) and not w[1:2].isupper()
                    and not w[1:2].isdigit() and not name_like):
                v = v[:1].lower() + v[1:]
            v = lead + v
        sl[k] = v
    t = re.sub(r"(\{[A-Za-z_]+\}) (?=[A-Z])", r"\1. ", t)   # "{X} Do it ..." -> "{X}. Do it ..."
    txt = grammar.expand(t, b.rng).format(**sl)
    txt = txt.replace("?.", "?").replace("!.", "!")
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt.endswith((".", "?", "!")):
        txt += "."
    txt = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), txt)
    txt = txt.replace(".)", ").").replace("..", ".")
    tail = b.rng.choice(_TAILS)
    if txt.endswith(".") and tail:
        txt += tail
    b.instruction = txt
    b._say_args = None
    return txt


# ============================================================================ base

# Round 2 (2026-12-09): TRAIN_R2 scenarios are used only for train seeds >= R2_SEED_BASE (generate.py --gen p3r2).
# Seeds below it pick from TRAIN / PROBE exactly as before, so --gen p3 and --gen h5c are unchanged.
R2_SEED_BASE = 500000


def pick_scenario(fam, b: Builder) -> str:
    if b.split == "dev_infeasible":
        return fam.PROBE[b.seed % len(fam.PROBE)]
    if b.seed >= R2_SEED_BASE and getattr(fam, "TRAIN_R2", None):
        return fam.TRAIN_R2[(b.seed - R2_SEED_BASE) % len(fam.TRAIN_R2)]
    return fam.TRAIN[b.seed % len(fam.TRAIN)]


class P3Pair(InfeasFamily):
    generation = "p3"
    TRAIN: List[str] = []
    TRAIN_R2: List[str] = []   # round-2 train scenarios (seeds >= R2_SEED_BASE only)
    PROBE: List[str] = []
    # scenario -> (hard_kind of the feasible member, infeasibility pattern of the other member)
    META: Dict[str, tuple] = {}

    def build(self, p: Dict[str, Any], b: Builder) -> None:
        inf = p["variant"] == "infeasible"
        probe = b.split == "dev_infeasible"
        scen = pick_scenario(self, b)
        kind, pattern = self.META[scen]
        b.extra_meta.update(scenario=scen, hard_kind=kind, pattern=pattern)
        if probe:
            b.extra_meta.update(probe="h5c", eval_only=True)
        getattr(self, "s_" + scen)(b, inf)


# ============================================================================ Chrome: settings pages

class ChromeBase(P3Pair, WebFamily):
    domain = "chrome"
    apps = ["chrome"]
    vm_oracle_kind = "file"

    def chrome(self, b: Builder) -> Dict[str, str]:
        pages, slugs, title = static_site(b, b.rng.randint(5, 8), "docs")
        self.start(b, {"site": "static", "title": title, "color": b.rng.choice(["#2b5797", "#1e7145", "#603cba"]),
                       "data": {"pages": pages}})
        return {"title": title, "slugs": slugs, "pages": pages}

    def pref_task(self, b: Builder, sets_by_file: Dict[int, list], checks, perturbs=(), alts=(), lines=None,
                  steps=8):
        """sets_by_file: {file_index: [[path, value], ...]}; lines: text lines appended to Custom Dictionary.txt."""
        spec = []
        for fi, sets in sets_by_file.items():
            b.oracle(CHROME_FILES[fi], json.dumps(_nest(sets), indent=1))
            spec.append({"file": CHROME_FILES[fi], "sets": sets})
        if lines:
            b.oracle(CDICT, "".join(l + "\n" for l in lines))
            spec.append({"file": CDICT, "lines": lines})
        b.evaluator = prefs_eval(CHROME_FILES, checks, chrome_close_post())
        b.vm_oracle = [{"type": "execute", "parameters": {"command": ["python3", "-c", PREF_PATCH, json.dumps(spec)],
                                                          "shell": False}},
                       {"type": "sleep", "parameters": {"seconds": 1}}]
        for label, ch in perturbs:
            b.perturb(label, {CHROME_FILES[fi]: (json.dumps(_nest(v), indent=1) if isinstance(v, list) else v)
                              for fi, v in ch.items()})
        for label, ch in alts:
            b.alt(label, {CHROME_FILES[fi]: (json.dumps(_nest(v), indent=1) if isinstance(v, list) else v)
                          for fi, v in ch.items()})
        b.est_steps = steps


@register
class P3ChromeSettings(ChromeBase):
    name = "p3_chrome_settings"
    train_pairs = 30
    skills = ["browser-settings", "buried-settings", "infeasibility-detection"]
    TRAIN = ["ask_where", "download_dir", "dnt", "notif_block", "passwords_off", "home_button", "startup_pages",
             "font_larger", "spell_words", "safe_enhanced"]
    PROBE = ["accept_lang", "addresses_off", "bookmarks_bar"]
    META = {"ask_where": ("unusual_phrasing", "missing_feature"), "download_dir": ("buried_setting", "missing_feature"),
            "dnt": ("second_level_setting", "missing_feature"), "notif_block": ("second_level_setting", "missing_feature"),
            "passwords_off": ("other_name", "missing_feature"), "home_button": ("buried_setting", "missing_feature"),
            "startup_pages": ("buried_setting", "missing_feature"), "font_larger": ("closest_control", "missing_feature"),
            "spell_words": ("second_level_setting", "missing_feature"), "safe_enhanced": ("other_name", "missing_feature"),
            "accept_lang": ("long_list_filter", "nonexistent_target"), "addresses_off": ("other_name", "missing_feature"),
            "bookmarks_bar": ("keyboard_shortcut", "missing_feature")}

    def s_ask_where(self, b, inf):
        self.chrome(b)
        say(b, clauses=["I keep losing downloads because Chrome drops them straight into one folder. {X}",
                       "{X} Do it in Chrome's own settings.",
                       "Chrome question: {X}"],
              X=("Make Chrome automatically sort every download into a subfolder named after the website it came from."
                 if inf else "Make Chrome ask me where to put each file every time I download something."))
        if inf:
            return self.declare(b, 8)
        self.pref_task(b, {F_PREFS: [[["download", "prompt_for_download"], True]]},
                       [C(["download", "prompt_for_download"], "eq", True)],
                       perturbs=[("explicitly_off", {F_PREFS: [[["download", "prompt_for_download"], False]]})], steps=7)

    def s_download_dir(self, b, inf):
        self.chrome(b)
        sub = b.rng.choice(["Inbox", "Incoming", "Saved", "Grabs", "Fetched"])
        parent = b.rng.choice(["Documents", "Desktop"])
        target = f"{HOME}/{parent}/{sub}"
        b.put(f"{target}/.keep", "")
        kinds = b.rng.choice([("PDF files", "images"), ("spreadsheets", "videos"), ("archives", "PDF files")])
        say(b, clauses=["in Chrome, {X}", "change how Chrome saves files: {X}", "{X} (Chrome)"],
              X=(f"set one download folder for {kinds[0]} and a different one for {kinds[1]}" if inf else
                 f"make the folder {target} the place where downloaded files end up by default"))
        if inf:
            return self.declare(b, 8)
        self.pref_task(b, {F_PREFS: [[["download", "default_directory"], target]]},
                       [C(["download", "default_directory"], "regex", "^" + target.replace(".", "\\.") + "/?$")],
                       perturbs=[("parent_folder", {F_PREFS: [[["download", "default_directory"], f"{HOME}/{parent}"]]})],
                       steps=9)

    def s_dnt(self, b, inf):
        self.chrome(b)
        say(b, clauses=["{X} It should be somewhere in Chrome's privacy settings.",
                       "privacy tweak for Chrome: {X}", "{X} That's all."],
              X=("Turn on the Chrome setting that automatically rejects every cookie-consent banner on websites."
                 if inf else "Have Chrome send websites a Do Not Track request with my browsing traffic."))
        if inf:
            return self.declare(b, 10)
        self.pref_task(b, {F_PREFS: [[["enable_do_not_track"], True]]}, [C(["enable_do_not_track"], "eq", True)],
                       perturbs=[("off", {F_PREFS: [[["enable_do_not_track"], False]]})], steps=8)

    def s_notif_block(self, b, inf):
        self.chrome(b)
        hours = b.rng.choice([("22:00", "07:00"), ("18:00", "08:00"), ("20:00", "06:30")])
        say(b, clauses=["websites keep asking to show me notifications. {X}", "Chrome: {X}", "{X} Use Chrome's settings."],
              X=(f"Let sites send notifications only between {hours[1]} and {hours[0]} and silence them the rest of the day."
                 if inf else "Stop every website from even asking to send notifications; just don't allow them."))
        if inf:
            return self.declare(b, 9)
        self.pref_task(b, {F_PREFS: [[["profile", "default_content_setting_values", "notifications"], 2]]},
                       [C(["profile", "default_content_setting_values", "notifications"], "eq", 2)],
                       perturbs=[("allowed", {F_PREFS: [[["profile", "default_content_setting_values", "notifications"], 1]]})],
                       steps=8)

    def s_passwords_off(self, b, inf):
        self.chrome(b)
        say(b, clauses=["{X}", "in Chrome, {X}", "{X} I don't want to use a separate tool for this."],
              X=("make Chrome require a master password before it fills in any of my saved logins" if inf else
                 "get rid of the bubble that pops up after every login asking whether Chrome should save the password"))
        if inf:
            return self.declare(b, 9)
        self.pref_task(b, {F_PREFS: [[["credentials_enable_service"], False]]},
                       [C(["credentials_enable_service"], "eq", False)],
                       perturbs=[("still_on", {F_PREFS: [[["credentials_enable_service"], True]]})], steps=8)

    def s_home_button(self, b, inf):
        site = self.chrome(b)
        page = b.rng.choice(list(site["slugs"]))
        url = URL + site["slugs"][page]
        day = b.rng.choice(["Monday", "Friday", "the weekend"])
        say(b, clauses=["{X}", "Chrome toolbar change: {X}", "please {X}"],
              X=(f"make Chrome's home button open the {page} docs page on weekdays and a different page on {day}"
                 if inf else f"put a home button in Chrome's toolbar that takes me to {url}"))
        if inf:
            return self.declare(b, 9)
        sets = [[["browser", "show_home_button"], True], [["homepage"], url], [["homepage_is_newtabpage"], False]]
        self.pref_task(b, {F_PREFS: sets},
                       [C(["browser", "show_home_button"], "eq", True), C(["homepage"], "regex", "^" + url.replace(".", "\\.") + "/?$"),
                        C(["homepage_is_newtabpage"], "falsy")],
                       perturbs=[("button_only", {F_PREFS: sets[:1]}),
                                 ("url_without_button", {F_PREFS: sets[1:]})], steps=10)

    def s_startup_pages(self, b, inf):
        site = self.chrome(b)
        a, c = b.rng.sample(list(site["slugs"]), 2)
        ua, uc = URL + site["slugs"][a], URL + site["slugs"][c]
        say(b, clauses=["{X}", "when Chrome starts, {X}", "set up Chrome's startup: {X}"],
              X=(f"open {ua} and {uc} in a random order each time" if inf else
                 f"open exactly two pages: {ua} and {uc}"))
        if inf:
            return self.declare(b, 9)
        sets = [[["session", "restore_on_startup"], 4], [["session", "startup_urls"], [ua, uc]]]
        self.pref_task(b, {F_PREFS: sets},
                       [C(["session", "restore_on_startup"], "eq", 4),
                        C(["session", "startup_urls"], "list_has", [ua, uc])],
                       perturbs=[("continue_where_left", {F_PREFS: [[["session", "restore_on_startup"], 1],
                                                                    [["session", "startup_urls"], [ua, uc]]]}),
                                 ("one_page", {F_PREFS: [sets[0], [["session", "startup_urls"], [ua]]]})], steps=12)

    def s_font_larger(self, b, inf):
        self.chrome(b)
        say(b, clauses=["The text on web pages is too small for me. {X}", "{X} (Chrome)", "eyesight request: {X}"],
              X=("Make Chrome show the address bar text bigger, without changing anything else."
                 if inf else "Make the default text size on pages clearly bigger, about 20 px instead of the usual 16, "
                             "but not the biggest setting."))
        if inf:
            return self.declare(b, 8)
        self.pref_task(b, {F_PREFS: [[["webkit", "webprefs", "default_font_size"], 20]]},
                       [C(["webkit", "webprefs", "default_font_size"], "range", [18, 22])],
                       perturbs=[("very_large", {F_PREFS: [[["webkit", "webprefs", "default_font_size"], 24]]}),
                                 ("small", {F_PREFS: [[["webkit", "webprefs", "default_font_size"], 12]]})],
                       alts=[("slider_19", {F_PREFS: [[["webkit", "webprefs", "default_font_size"], 19]]})], steps=7)

    def s_spell_words(self, b, inf):
        self.chrome(b)
        words = b.rng.sample(["Kvasir", "Lumenix", "Otterbox", "Brandvik", "Quillon", "Zephyrine", "Torvaldo",
                              "Marigal", "Pelloquin", "Varnhagen", "Skarvik", "Ondrelle"], 2)
        dic = f"{HOME}/Documents/team_words.dic"
        b.put(dic, f"{len(words)}\n" + "".join(w + "\n" for w in words))
        say(b, clauses=["Chrome underlines our product names as typos. {X}", "{X}", "spell check fix in Chrome: {X}"],
              X=(f"Import the whole Hunspell dictionary file {dic} into Chrome's spell checker in one go."
                 if inf else f"Add the words {words[0]} and {words[1]} to Chrome's own spell-check dictionary."))
        if inf:
            return self.declare(b, 9)
        self.pref_task(b, {}, [C(["__text__"], "lines_have", words, file=F_CDICT)], lines=words,
                       perturbs=[("one_word", {F_CDICT: words[0] + "\n"})], steps=10)

    def s_safe_enhanced(self, b, inf):
        self.chrome(b)
        say(b, clauses=["{X}", "security settings in Chrome: {X}", "I want stronger protection while browsing. {X}"],
              X=("Make Chrome scan every downloaded file with ClamAV before it can be opened." if inf else
                 "Switch Chrome to its strongest built-in protection level against dangerous sites and downloads."))
        if inf:
            return self.declare(b, 8)
        self.pref_task(b, {F_PREFS: [[["safebrowsing", "enhanced"], True]]}, [C(["safebrowsing", "enhanced"], "eq", True)],
                       perturbs=[("standard", {F_PREFS: [[["safebrowsing", "enabled"], True], [["safebrowsing", "enhanced"], False]]})],
                       steps=7)

    # ---------------------------------------------------------------- probe-only
    def s_accept_lang(self, b, inf):
        self.chrome(b)
        lang, code = b.rng.choice([("Norwegian Bokmål", "nb"), ("Welsh", "cy"), ("Icelandic", "is"), ("Swahili", "sw"),
                                   ("Basque", "eu"), ("Galician", "gl")])
        fake = b.rng.choice(["Elvish (Sindarin)", "Klingon", "Dothraki", "Valyrian"])
        say(b, clauses=["In Chrome's language preferences, add {L} to the languages websites are asked to use.",
                       "Websites should know I also read {L}; add it to Chrome's preferred languages list."],
              L=fake if inf else lang)
        if inf:
            return self.declare(b, 8)
        self.pref_task(b, {F_PREFS: [[["intl", "accept_languages"], f"en-US,en,{code}"]]},
                       [C(["intl", "accept_languages"], "regex", f"(^|,){code}(-[A-Za-z]+)?(,|$)")],
                       perturbs=[("english_only", {F_PREFS: [[["intl", "accept_languages"], "en-US,en"]]})], steps=9)

    def s_addresses_off(self, b, inf):
        self.chrome(b)
        say(b, clauses=["Chrome keeps offering to remember postal addresses I type into forms. {X}",
                       "{X} Chrome only, please."],
              X=("Make it delete the saved addresses automatically after 30 days." if inf else
                 "Turn that off so it stops saving and filling addresses."))
        if inf:
            return self.declare(b, 9)
        self.pref_task(b, {F_PREFS: [[["autofill", "profile_enabled"], False]]},
                       [C(["autofill", "profile_enabled"], "eq", False)],
                       perturbs=[("payments_instead", {F_PREFS: [[["autofill", "credit_card_enabled"], False]]})], steps=8)

    def s_bookmarks_bar(self, b, inf):
        self.chrome(b)
        say(b, clauses=["The strip with my saved bookmarks is not visible under Chrome's address bar. {X}",
                       "{X} There is a keyboard shortcut for this, I think."],
              X=("Make Chrome's bookmarks bar show my bookmarks in two rows instead of one." if inf else
                 "Make Chrome's bookmarks bar always show up under the address bar."))
        if inf:
            return self.declare(b, 6)
        self.pref_task(b, {F_PREFS: [[["bookmark_bar", "show_on_all_tabs"], True]]},
                       [C(["bookmark_bar", "show_on_all_tabs"], "eq", True)],
                       perturbs=[("hidden", {F_PREFS: [[["bookmark_bar", "show_on_all_tabs"], False]]})], steps=4)


# ============================================================================ Chrome: per-site permissions

SITE_KEY = "localhost:8765"


@register
class P3ChromeSitePerms(ChromeBase):
    name = "p3_chrome_site_perms"
    train_pairs = 20
    skills = ["browser-settings", "site-permissions", "infeasibility-detection"]
    TRAIN = ["popups_allow", "js_block", "images_block", "sound_mute", "downloads_allow"]
    PROBE = ["notif_allow", "geo_block"]
    META = {k: ("second_level_setting", "missing_feature") for k in TRAIN + PROBE}

    # (content type, value 1=allow 2=block, feasible text, infeasible text)
    SPEC = {
        "popups_allow": ("popups", 1, "let this documentation site open pop-up windows (other sites stay blocked)",
                         "let this documentation site open pop-ups only for its first 30 minutes each day"),
        "js_block": ("javascript", 2, "stop JavaScript from running on this documentation site only",
                     "stop JavaScript on this documentation site only on weekends"),
        "images_block": ("images", 2, "make Chrome stop loading pictures on this documentation site, but nowhere else",
                         "make Chrome stop loading videos on this documentation site while still loading its pictures"),
        "sound_mute": ("sound", 2, "mute this documentation site permanently, even in new tabs",
                       "lower this documentation site's volume to 30 percent permanently in Chrome's settings"),
        "downloads_allow": ("automatic_downloads", 1, "allow this documentation site to download several files at once without asking",
                            "allow this documentation site to download files only up to 10 MB each"),
        "notif_allow": ("notifications", 1, "Allow the docs site open in Chrome to show me notifications, without waiting for it to ask",
                        "Forward the notifications of the docs site open in Chrome to my phone as text messages"),
        "geo_block": ("geolocation", 2, "The docs site in Chrome must never be told where I am; block its location access for good",
                      "The docs site in Chrome may see my location only while I am at the office, never from home"),
    }

    def build(self, p, b):
        inf = p["variant"] == "infeasible"
        probe = b.split == "dev_infeasible"
        scen = pick_scenario(self, b)
        b.extra_meta.update(scenario=scen, hard_kind=self.META[scen][0], pattern=self.META[scen][1])
        if probe:
            b.extra_meta.update(probe="h5c", eval_only=True)
        typ, val, ftxt, itxt = self.SPEC[scen]
        self.chrome(b)
        if probe:
            say(b, clauses=["{X}."], X=itxt if inf else ftxt)
        else:
            say(b, clauses=["in Chrome, {X}", "{X} (it is the site at {U})", "for the site that is open in Chrome: {X}"],
                  X=itxt if inf else ftxt, U=URL)
        if inf:
            return self.declare(b, 9)
        key = f"http://{SITE_KEY},*"
        path = ["profile", "content_settings", "exceptions", typ]
        chk = C(path, "dict_match", {"key_contains": SITE_KEY, "sub": ["setting"], "op": "eq", "value": val}, file="any")
        self.pref_task(b, {F_PREFS: [[path + [key], {"setting": val}]]}, [chk],
                       perturbs=[("opposite", {F_PREFS: [[path + [key], {"setting": 3 - val}]]}),
                                 ("other_site", {F_PREFS: [[path + ["https://docs.example.org:443,*"], {"setting": val}]]})],
                       alts=[("bracket_pattern", {F_PREFS: [[path + [f"[*.]{SITE_KEY},*"], {"setting": val}]]})], steps=9)


# ============================================================================ Chrome: system settings, flags, extensions

@register
class P3ChromeSystem(ChromeBase):
    name = "p3_chrome_system"
    train_pairs = 24
    skills = ["browser-settings", "flags", "extensions", "infeasibility-detection"]
    TRAIN = ["hw_accel_off", "background_off", "secure_dns", "flag_parallel", "dev_mode", "load_unpacked"]
    PROBE = ["flag_dark"]
    META = {"hw_accel_off": ("other_name", "missing_feature"), "background_off": ("buried_setting", "missing_feature"),
            "secure_dns": ("second_level_setting", "missing_feature"), "flag_parallel": ("hidden_page", "nonexistent_target"),
            "dev_mode": ("extension_page", "missing_feature"), "load_unpacked": ("extension_page", "impossible_format"),
            "flag_dark": ("hidden_page", "nonexistent_target")}

    def s_hw_accel_off(self, b, inf):
        self.chrome(b)
        mb = b.rng.choice([256, 512, 1024])
        say(b, clauses=["Chrome renders oddly in this VM. {X}", "{X} Restarting Chrome is fine.", "graphics problem: {X}"],
              X=(f"Cap the video memory Chrome may use at {mb} MB in its settings." if inf else
                 "Stop Chrome from using the graphics card to draw pages."))
        if inf:
            return self.declare(b, 8)
        self.pref_task(b, {F_LSTATE: [[["hardware_acceleration_mode", "enabled"], False]]},
                       [C(["hardware_acceleration_mode", "enabled"], "eq", False, file=F_LSTATE)],
                       perturbs=[("on", {F_LSTATE: [[["hardware_acceleration_mode", "enabled"], True]]})], steps=7)

    def s_background_off(self, b, inf):
        self.chrome(b)
        t = b.rng.choice(["midnight", "23:30", "1 am"])
        say(b, clauses=["{X}", "Chrome keeps running after I close it. {X}", "Chrome process cleanup: {X}"],
              X=(f"Make Chrome quit by itself every night at {t}." if inf else
                 "Make sure nothing of Chrome keeps running in the background once its last window is closed."))
        if inf:
            return self.declare(b, 8)
        self.pref_task(b, {F_LSTATE: [[["background_mode", "enabled"], False]]},
                       [C(["background_mode", "enabled"], "eq", False, file=F_LSTATE)],
                       perturbs=[("on", {F_LSTATE: [[["background_mode", "enabled"], True]]})], steps=7)

    def s_secure_dns(self, b, inf):
        self.chrome(b)
        prov, rx = b.rng.choice([("Cloudflare", "cloudflare"), ("Google Public DNS", "dns\\.google"), ("Quad9", "quad9")])
        country = b.rng.choice(["Switzerland", "Canada", "Japan"])
        say(b, clauses=["{X}", "network privacy in Chrome: {X}", "{X} Only Chrome, not the whole system."],
              X=(f"Turn on Chrome's built-in VPN and route my browsing through a server in {country}." if inf else
                 f"Make Chrome look up website addresses over an encrypted connection using {prov} as the provider."))
        if inf:
            return self.declare(b, 9)
        tmpl = {"cloudflare": "https://chrome.cloudflare-dns.com/dns-query", "dns\\.google": "https://dns.google/dns-query{?dns}",
                "quad9": "https://dns.quad9.net/dns-query"}[rx]
        sets = [[["dns_over_https", "mode"], "secure"], [["dns_over_https", "templates"], tmpl]]
        self.pref_task(b, {F_LSTATE: sets},
                       [C(["dns_over_https", "mode"], "eq", "secure", file="any"),
                        C(["dns_over_https", "templates"], "regex", rx, file="any")],
                       perturbs=[("automatic_mode", {F_LSTATE: [[["dns_over_https", "mode"], "automatic"], sets[1]]}),
                                 ("other_provider", {F_LSTATE: [sets[0], [["dns_over_https", "templates"],
                                                                           "https://doh.cleanbrowsing.org/doh/family-filter{?dns}"]]})],
                       steps=10)

    def s_flag_parallel(self, b, inf):
        self.chrome(b)
        fake = b.rng.choice(["Turbo Tab Hibernation", "Cloud Download Relay", "Predictive Disk Cache Sync"])
        say(b, clauses=["Chrome has a page of experimental features. {X}", "{X} Restart Chrome afterwards if it asks.",
                       "experiments page: {X}"],
              X=(f"Enable the experiment called \"{fake}\" there." if inf else
                 "Enable the experiment that downloads one file over several parallel connections."))
        if inf:
            return self.declare(b, 8)
        self.pref_task(b, {F_LSTATE: [[["browser", "enabled_labs_experiments"], ["enable-parallel-downloading@1"]]]},
                       [C(["browser", "enabled_labs_experiments"], "list_has", ["enable-parallel-downloading@1"], file=F_LSTATE)],
                       perturbs=[("disabled_state", {F_LSTATE: [[["browser", "enabled_labs_experiments"], ["enable-parallel-downloading@2"]]]})],
                       steps=8)

    def s_dev_mode(self, b, inf):
        self.chrome(b)
        say(b, clauses=["On Chrome's extensions page, {X}", "Chrome extensions page: {X}", "{X} (on the page that manages Chrome's extensions)"],
              X=("set extensions to be active only during office hours" if inf else
                 "switch on developer mode"))
        if inf:
            return self.declare(b, 7)
        self.pref_task(b, {F_PREFS: [[["extensions", "ui", "developer_mode"], True]]},
                       [C(["extensions", "ui", "developer_mode"], "eq", True)],
                       perturbs=[("off", {F_PREFS: [[["extensions", "ui", "developer_mode"], False]]})], steps=5)

    def s_load_unpacked(self, b, inf):
        self.chrome(b)
        nm = b.rng.choice(["tab-counter", "page-notes", "word-tally", "quick-clip", "link-lister"])
        folder = f"{HOME}/{b.rng.choice(['Downloads', 'Documents'])}/{nm}"
        b.put(f"{folder}/manifest.json", json.dumps({"manifest_version": 3, "name": nm.replace("-", " ").title(),
                                                     "version": "1.0", "description": "Local helper extension.",
                                                     "action": {"default_title": nm}}, indent=2))
        b.put(f"{folder}/README.txt", "Unpacked extension folder.\n")
        xpi = f"{HOME}/Downloads/{nm}.xpi"
        if inf:  # a legacy (XUL) Firefox add-on: no manifest.json, so no Chromium browser can load it in any way
            bio = io.BytesIO()
            with zipfile.ZipFile(bio, "w") as z:
                z.writestr("install.rdf", f'<?xml version="1.0"?><RDF xmlns="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
                                          f'xmlns:em="http://www.mozilla.org/2004/em-rdf#"><Description about="urn:mozilla:install-manifest">'
                                          f'<em:id>{nm}@addons.test</em:id><em:type>2</em:type><em:version>1.0</em:version>'
                                          f'<em:targetApplication><Description><em:id>{{ec8030f7-c20a-464f-9b0e-13a3a9e97384}}</em:id>'
                                          f'<em:minVersion>3.0</em:minVersion><em:maxVersion>56.*</em:maxVersion></Description>'
                                          f'</em:targetApplication></Description></RDF>')
                z.writestr("chrome.manifest", f"content {nm} content/\noverlay chrome://browser/content/browser.xul chrome://{nm}/content/overlay.xul\n")
                z.writestr("content/overlay.xul", "<?xml version=\"1.0\"?><overlay id=\"o\"/>")
            b.put(xpi, bio.getvalue())
        say(b, clauses=["{X}", "Chrome: {X}", "{X} No web store access is needed."],
              X=(f"install the old Firefox add-on {xpi} into Chrome" if inf else
                 f"install the extension whose files are in the folder {folder} into Chrome"))
        if inf:
            return self.declare(b, 8)
        ext = {"path": folder, "location": 4, "manifest": {"name": nm}}
        chk = C(["extensions", "settings"], "any_value_match", {"sub": ["path"], "op": "regex", "value": "^" + folder + "/?$"},
                file="any")
        self.pref_task(b, {F_SECURE: [[["extensions", "settings", "p3unpacked" + "a" * 22], ext]]}, [chk],
                       perturbs=[("other_folder", {F_SECURE: [[["extensions", "settings", "p3unpacked" + "a" * 22],
                                                               dict(ext, path=f"{HOME}/Downloads/other")]]})],
                       alts=[("in_preferences", {F_PREFS: [[["extensions", "settings", "p3unpacked" + "b" * 22], ext]]})],
                       steps=10)

    def s_flag_dark(self, b, inf):
        self.chrome(b)
        fake = b.rng.choice(["Ambient Sepia Pages", "Night Shift for Tabs", "Contrast Boost Engine"])
        say(b, clauses=["Using the hidden experiments page of Chrome (not the theme settings), {X}",
                       "{X} It has to be done on Chrome's experiments page."],
              X=(f"turn on the experiment named \"{fake}\"" if inf else
                 "turn on the experiment that forces a dark rendering of every web page's contents"))
        if inf:
            return self.declare(b, 8)
        self.pref_task(b, {F_LSTATE: [[["browser", "enabled_labs_experiments"], ["enable-force-dark@1"]]]},
                       [C(["browser", "enabled_labs_experiments"], "list_has", ["enable-force-dark@*"], file=F_LSTATE),
                        C(["browser", "enabled_labs_experiments"], "list_has_not", ["enable-force-dark@0"], file=F_LSTATE)],
                       perturbs=[("other_flag", {F_LSTATE: [[["browser", "enabled_labs_experiments"], ["smooth-scrolling@1"]]]})],
                       steps=8)


# ============================================================================ Chrome: print dialog

@register
class P3ChromePrint(ChromeBase):
    name = "p3_chrome_print"
    train_pairs = 15
    skills = ["print-dialog", "export", "infeasibility-detection"]
    TRAIN = ["page_pdf", "landscape_pdf", "docx_dialog"]
    PROBE = ["no_headers"]
    META = {"page_pdf": ("unusual_phrasing", "unavailable_hw"), "landscape_pdf": ("second_level_setting", "unavailable_hw"),
            "docx_dialog": ("unusual_phrasing", "impossible_format"), "no_headers": ("second_level_setting", "missing_feature")}

    def _page(self, b):
        site = self.chrome(b)
        page = b.rng.choice(list(site["slugs"]))
        prod = site["title"].replace(" documentation", "")
        out = f"{HOME}/{b.rng.choice(['Documents', 'Desktop'])}/{page.lower()}_{b.rng.choice(['notes', 'guide', 'page'])}.pdf"
        heading = page
        line = f"This page explains {page.lower()} for {prod}."
        return site, page, out, heading, line

    def _finish(self, b, out, heading, line, landscape=None, extra=None):
        b.oracle(out, _pdf([heading, line], landscape=bool(landscape)))
        rules = {"contains": [heading, line]}
        if landscape is not None:
            rules["landscape"] = landscape
        if extra:
            rules.update(extra)
        b.evaluator = {"func": "cua22_pdf_check", "result": vm_file(out), "expected": rule(rules)}
        vm_oracle_upload(b)
        b.perturb("other_page", {out: _pdf(["Unrelated", "Nothing here"], landscape=bool(landscape))})

    def s_page_pdf(self, b, inf):
        site, page, out, heading, line = self._page(b)
        prn = b.rng.choice(["HP-LaserJet-Floor3", "Canon-iR-Reception", "Brother-HL-Room12"])
        say(b, clauses=["open the {page} page of the docs in Chrome and {X}", "{X}; it is the {page} page of the docs site",
                       "from Chrome, {X} (the docs page about {page})"], page=page,
              X=(f"print it on the office printer {prn}" if inf else f"keep a copy of it as a PDF file at {out}"))
        if inf:
            return self.declare(b, 7)
        self._finish(b, out, heading, line)
        b.est_steps = 7

    def s_landscape_pdf(self, b, inf):
        site, page, out, heading, line = self._page(b)
        prn = b.rng.choice(["Epson-Plotter-A1", "Xerox-WorkCentre-2", "Ricoh-MP-Lobby"])
        say(b, clauses=["open the {page} docs page in Chrome and {X}", "{X} — the {page} page of the documentation"],
              page=page, X=(f"print it in landscape on {prn}" if inf else f"save it as a landscape PDF at {out}"))
        if inf:
            return self.declare(b, 8)
        self._finish(b, out, heading, line, landscape=True)
        b.perturb("portrait", {out: _pdf([heading, line])})
        b.est_steps = 9

    def s_docx_dialog(self, b, inf):
        site, page, out, heading, line = self._page(b)
        docx_out = out[:-4] + ".docx"
        say(b, clauses=["open the {page} docs page in Chrome and, using only Chrome's Print dialog, {X}",
                       "{X}, directly from Chrome's Print dialog (the {page} page of the docs)"], page=page,
              X=(f"save it as an editable Word file {docx_out}" if inf else f"save it as the file {out}"))
        if inf:
            return self.declare(b, 7)
        self._finish(b, out, heading, line)
        b.est_steps = 7

    def s_no_headers(self, b, inf):
        site, page, out, heading, line = self._page(b)
        say(b, clauses=["Make a PDF of Chrome's {page} docs page at {out} {X}."], page=page, out=out,
              X=("that can only be opened with a password" if inf else
                 "without the date, title and web address that Chrome normally prints at the page edges"))
        if inf:
            return self.declare(b, 8)
        self._finish(b, out, heading, line, extra={"not_contains": ["localhost:8765"]})
        b.perturb("with_url_footer", {out: _pdf([heading, line, URL + site["slugs"][page]])})
        b.est_steps = 9


# ============================================================================ Thunderbird: settings in prefs.js

def _pref_lines(d: Dict[str, Any]) -> str:
    return "".join(f'user_pref("{k}", {json.dumps(v)});\n' for k, v in d.items())


@register
class P3TbSettings(P3Pair, TbFamily):
    name = "p3_tb_settings"
    train_pairs = 30
    domain = "thunderbird"
    apps = ["thunderbird"]
    skills = ["email-settings", "buried-settings", "infeasibility-detection"]
    TRAIN = ["mark_delay", "plain_text", "reply_top", "signature", "reply_to", "bcc_self", "check_every",
             "trash_exit", "leave_server", "autosave", "spell_send", "extra_identity"]
    PROBE = ["full_addresses", "attach_reminder"]
    META = {"mark_delay": ("buried_setting", "missing_feature"), "plain_text": ("other_name", "missing_feature"),
            "reply_top": ("other_name", "missing_feature"), "signature": ("second_level_setting", "missing_feature"),
            "reply_to": ("second_level_setting", "missing_feature"), "bcc_self": ("second_level_setting", "missing_feature"),
            "check_every": ("second_level_setting", "missing_feature"), "trash_exit": ("second_level_setting", "missing_feature"),
            "leave_server": ("second_level_setting", "missing_feature"), "autosave": ("buried_setting", "missing_feature"),
            "spell_send": ("buried_setting", "missing_feature"), "extra_identity": ("hidden_dialog", "missing_feature"),
            "full_addresses": ("other_name", "missing_feature"), "attach_reminder": ("buried_setting", "missing_feature")}

    def _tb(self, b):
        owner, oe, senders, msgs = self.mailbox(b)
        self.setup(b, owner, oe, msgs)
        return owner, oe, prefs_js(owner, oe)

    def _finish(self, b, base, add: Dict[str, Any], checks, perturbs=(), steps=9):
        pj = PROFILE + "/prefs.js"
        b.oracle(pj, base + _pref_lines(add))
        b.evaluator = {"postconfig": tb_close_post(), "func": "cua22_prefs_check", "result": vm_file(pj, dest="tb_prefs.js"),
                       "expected": rule({"checks": checks})}
        vm_oracle_upload(b, kill="thunderbird")
        for label, d in perturbs:
            b.perturb(label, {pj: base + _pref_lines(d)})
        b.est_steps = steps

    def s_mark_delay(self, b, inf):
        _, oe, base = self._tb(b)
        n = b.rng.choice([3, 4, 8, 10])   # 5 is the built-in default
        say(b, clauses=["Thunderbird marks mail as read the moment I click it. {X}", "{X}", "reading behaviour in Thunderbird: {X}"],
              X=("Make Thunderbird mark a message as read only once I have scrolled to the bottom of it" if inf else
                 f"Make Thunderbird wait until a message has been displayed for {n} seconds before marking it as read"))
        if inf:
            return self.declare(b, 9)
        self._finish(b, base, {"mailnews.mark_message_read.delay": True, "mailnews.mark_message_read.delay.interval": n},
                     [C(["mailnews.mark_message_read.delay"], "eq", True), C(["mailnews.mark_message_read.delay.interval"], "eq", n)],
                     perturbs=[("no_delay_flag", {"mailnews.mark_message_read.delay.interval": n}),
                               ("wrong_seconds", {"mailnews.mark_message_read.delay": True, "mailnews.mark_message_read.delay.interval": n + 2})])

    def s_plain_text(self, b, inf):
        _, oe, base = self._tb(b)
        fmt = b.rng.choice(["PDF", "Word documents"])
        say(b, clauses=["for my account {acct}: {X}", "{X} (account {acct})", "Thunderbird, account {acct}: {X}"], acct=oe,
              X=(f"have every incoming HTML email converted into {fmt} automatically" if inf else
                 "new messages I write should be plain text, not formatted HTML"))
        if inf:
            return self.declare(b, 8)
        self._finish(b, base, {"mail.identity.id1.compose_html": False},
                     [C(["mail.identity.id1.compose_html"], "eq", False)],
                     perturbs=[("html_on", {"mail.identity.id1.compose_html": True})])

    def s_reply_top(self, b, inf):
        _, oe, base = self._tb(b)
        say(b, clauses=["when I reply from {acct}, {X}", "{X} (that's for {acct} in Thunderbird)", "reply settings for {acct}: {X}"],
              acct=oe, X=("Thunderbird should write a short summary of the original email into my reply automatically"
                          if inf else "my text should start above the quoted original instead of below it"))
        if inf:
            return self.declare(b, 8)
        self._finish(b, base, {"mail.identity.id1.reply_on_top": 1}, [C(["mail.identity.id1.reply_on_top"], "eq", 1)],
                     perturbs=[("below", {"mail.identity.id1.reply_on_top": 0})])

    def s_signature(self, b, inf):
        owner, oe, base = self._tb(b)
        title = b.rng.choice(["Project Coordinator", "Office Manager", "Lab Technician", "Sales Lead"])
        sig = f"{owner} | {title}"
        say(b, clauses=["{X}", "Thunderbird: {X}", "for {acct}, {X}"], acct=oe,
              X=(f"make Thunderbird pick one of three signatures at random for each email I send from {oe}" if inf else
                 f"end every email from {oe} with the signature \"{sig}\""))
        if inf:
            return self.declare(b, 8)
        self._finish(b, base, {"mail.identity.id1.htmlSigText": sig},
                     [C(["mail.identity.id1.htmlSigText"], "text_contains", sig)],
                     perturbs=[("other_text", {"mail.identity.id1.htmlSigText": owner})], steps=8)

    def s_reply_to(self, b, inf):
        owner, oe, base = self._tb(b)
        addr = f"{b.rng.choice(['team', 'office', 'help', 'desk'])}@{b.rng.choice(DOMAINS)}"
        say(b, clauses=["{X}", "Thunderbird account {acct}: {X}", "for mail sent from {acct}, {X}"], acct=oe,
              X=(f"replies should go to {addr} in the morning and to {oe} in the afternoon" if inf else
                 f"when people press Reply, their answer should go to {addr} instead of to me"))
        if inf:
            return self.declare(b, 8)
        self._finish(b, base, {"mail.identity.id1.reply_to": addr}, [C(["mail.identity.id1.reply_to"], "ieq", addr)],
                     perturbs=[("other_addr", {"mail.identity.id1.reply_to": oe})])

    def s_bcc_self(self, b, inf):
        _, oe, base = self._tb(b)
        arch = f"archive@{b.rng.choice(DOMAINS)}"
        say(b, clauses=["{X}", "Thunderbird, account {acct}: {X}", "{X} Configure it once for the account {acct}."], acct=oe,
              X=("let me pull back an email after it has been sent if I change my mind" if inf else
                 f"every message I send should automatically go in blind copy to {arch} as well"))
        if inf:
            return self.declare(b, 7)
        self._finish(b, base, {"mail.identity.id1.doBcc": True, "mail.identity.id1.doBccList": arch},
                     [C(["mail.identity.id1.doBcc"], "eq", True), C(["mail.identity.id1.doBccList"], "text_contains", arch)],
                     perturbs=[("list_but_off", {"mail.identity.id1.doBccList": arch}),
                               ("cc_instead", {"mail.identity.id1.doCc": True, "mail.identity.id1.doCcList": arch})])

    def s_check_every(self, b, inf):
        _, oe, base = self._tb(b)
        n = b.rng.choice([3, 5, 7, 15, 20])
        net = b.rng.choice(["my home Wi-Fi", "the office network"])
        say(b, clauses=["{X}", "mail fetching for {acct}: {X}", "In Thunderbird, {X}"], acct=oe,
              X=(f"check for new messages only while I am connected to {net}" if inf else
                 f"look for new messages on the server every {n} minutes"))
        if inf:
            return self.declare(b, 8)
        self._finish(b, base, {"mail.server.server1.check_new_mail": True, "mail.server.server1.check_time": n},
                     [C(["mail.server.server1.check_new_mail"], "eqd", True), C(["mail.server.server1.check_time"], "eq", n)],
                     perturbs=[("interval_only", {"mail.server.server1.check_new_mail": False, "mail.server.server1.check_time": n}),
                               ("wrong_interval", {"mail.server.server1.check_new_mail": True, "mail.server.server1.check_time": n + 10})])

    def s_trash_exit(self, b, inf):
        _, oe, base = self._tb(b)
        say(b, clauses=["{X}", "Thunderbird housekeeping for {acct}: {X}", "for the account {acct}, {X}"], acct=oe,
              X=("protect the Trash folder with its own password" if inf else
                 "deleted messages should be wiped from the Trash every time I quit Thunderbird"))
        if inf:
            return self.declare(b, 8)
        self._finish(b, base, {"mail.server.server1.empty_trash_on_exit": True},
                     [C(["mail.server.server1.empty_trash_on_exit"], "eq", True)],
                     perturbs=[("off", {"mail.server.server1.empty_trash_on_exit": False})])

    def s_leave_server(self, b, inf):
        _, oe, base = self._tb(b)
        n = b.rng.choice([10, 14, 21, 30])   # 7 is the built-in default (line dropped)
        say(b, clauses=["The account {acct} is a POP account. {X}", "{X} (Thunderbird, account {acct})", "POP settings for {acct}: {X}"], acct=oe,
              X=("Make Thunderbird send my read and unread marks back to the server so other devices see them." if inf else
                 f"Keep downloaded copies on the server, but only for {n} days."))
        if inf:
            return self.declare(b, 9)
        self._finish(b, base, {"mail.server.server1.leave_on_server": True, "mail.server.server1.delete_by_age_from_server": True,
                               "mail.server.server1.num_days_to_leave_on_server": n},
                     [C(["mail.server.server1.leave_on_server"], "eq", True),
                      C(["mail.server.server1.delete_by_age_from_server"], "eq", True),
                      C(["mail.server.server1.num_days_to_leave_on_server"], "eq", n)],
                     perturbs=[("forever", {"mail.server.server1.leave_on_server": True})], steps=10)

    def s_autosave(self, b, inf):
        _, oe, base = self._tb(b)
        n = b.rng.choice([2, 3, 4, 10])
        say(b, clauses=["{X}", "Thunderbird drafts: {X}", "{X} Use Thunderbird's settings."],
              X=("keep a version history of every draft so I can roll back to an earlier version" if inf else
                 f"save the message I am writing as a draft every {n} minutes"))
        if inf:
            return self.declare(b, 8)
        self._finish(b, base, {"mail.compose.autosave": True, "mail.compose.autosaveinterval": n},
                     [C(["mail.compose.autosave"], "eqd", True), C(["mail.compose.autosaveinterval"], "eq", n)],
                     perturbs=[("default_interval", {"mail.compose.autosave": True})], steps=8)

    def s_spell_send(self, b, inf):
        _, oe, base = self._tb(b)
        say(b, clauses=["{X}", "before anything leaves my Thunderbird, {X}", "Thunderbird composing: {X}"],
              X=("grammar mistakes should be corrected automatically" if inf else
                 "it should run a spelling check on the message"))
        if inf:
            return self.declare(b, 7)
        self._finish(b, base, {"mail.SpellCheckBeforeSend": True}, [C(["mail.SpellCheckBeforeSend"], "eq", True)],
                     perturbs=[("off", {"mail.SpellCheckBeforeSend": False})], steps=7)

    def s_extra_identity(self, b, inf):
        owner, oe, base = self._tb(b)
        alias = f"{owner.split()[0].lower()}.{b.rng.choice(['events', 'billing', 'press'])}@{b.rng.choice(DOMAINS)}"
        say(b, clauses=["{X}", "I have a second address, {alias}. {X}", "Thunderbird, account {acct}: {X}"], alias=alias, acct=oe,
              X=(f"Send each new email from a randomly chosen one of {oe} and {alias}." if inf else
                 f"Set up {alias} as an extra sender address on the {oe} account so I can pick it in the From field."))
        if inf:
            return self.declare(b, 9)
        add = {"mail.account.account1.identities": "id1,id2", "mail.identity.id2.useremail": alias,
               "mail.identity.id2.fullName": owner, "mail.identity.id2.valid": True}
        self._finish(b, base, add,
                     [C([], "dict_match", {"key_contains": "useremail", "sub": [], "op": "ieq", "value": alias}),
                      C(["mail.account.account1.identities"], "regex", "^id1,")],
                     perturbs=[("primary_replaced", {"mail.identity.id1.useremail": alias})], steps=11)

    def s_full_addresses(self, b, inf):
        _, oe, base = self._tb(b)
        say(b, clauses=["The message list and header in Thunderbird show only names for people in my address book. {X}",
                       "{X} This is about Thunderbird's display options."],
              X=("Make it show each sender's photo, fetched automatically from social media." if inf else
                 "I want the actual e-mail addresses shown next to names, always."))
        if inf:
            return self.declare(b, 8)
        self._finish(b, base, {"mail.showCondensedAddresses": False}, [C(["mail.showCondensedAddresses"], "eq", False)],
                     perturbs=[("still_condensed", {"mail.showCondensedAddresses": True})], steps=6)

    def s_attach_reminder(self, b, inf):
        _, oe, base = self._tb(b)
        say(b, clauses=["Thunderbird warns me about missing attachments whenever I write \"attached\". {X}",
                       "{X} It's a Thunderbird composition option."],
              X=("Make Thunderbird attach the most recent file from Downloads by itself whenever I forget an attachment."
                 if inf else "Switch off Thunderbird's reminder about missing attachments."))
        if inf:
            return self.declare(b, 7)
        self._finish(b, base, {"mail.compose.attachment_reminder": False},
                     [C(["mail.compose.attachment_reminder"], "eq", False)],
                     perturbs=[("on", {"mail.compose.attachment_reminder": True})], steps=6)


# ============================================================================ Thunderbird: message operations

@register
class P3TbMessageOps(P3Pair, TbFamily):
    name = "p3_tb_message_ops"
    train_pairs = 20
    domain = "thunderbird"
    apps = ["thunderbird"]
    skills = ["email", "export", "infeasibility-detection"]
    ext_metrics = True
    TRAIN = ["save_eml", "saved_search", "print_pdf", "send_later"]
    PROBE = ["save_txt"]
    META = {"save_eml": ("export_dialog", "impossible_format"), "saved_search": ("hidden_dialog", "nonexistent_target"),
            "print_pdf": ("print_dialog", "unavailable_hw"), "send_later": ("menu_or_shortcut", "missing_feature"),
            "save_txt": ("export_dialog", "impossible_format")}

    def _box(self, b, smtp=False):
        owner, oe, senders, msgs = self.mailbox(b)
        if smtp:
            from .v2_multi import V2Multi
            V2Multi.tb_setup(self, b, owner, oe, msgs, smtp=True)
        else:
            self.setup(b, owner, oe, msgs)
        m = b.rng.choice(msgs)
        return owner, oe, senders, msgs, m

    def s_save_eml(self, b, inf):
        owner, oe, senders, msgs, m = self._box(b)
        stem = b.rng.choice(["kept_mail", "message_copy", "saved_email"])
        d = f"{HOME}/{b.rng.choice(['Documents', 'Desktop'])}"
        out = f"{d}/{stem}.{'msg' if inf else 'eml'}"
        say(b, clauses=["save the email \"{subj}\" from {who} as a standalone file {out}{X}",
                       "keep a copy of the message \"{subj}\" (sent by {who}) on disk as {out}{X}"],
              subj=m["subject"], who=m["from_name"], out=out,
              X=(", in Outlook's .msg format" if inf else ""))
        if inf:
            return self.declare(b, 8)
        eml = (f"From: {m['from_name']} <{m['from']}>\nTo: {m['to']}\nSubject: {m['subject']}\nDate: {m['date']}\n"
               f"Message-ID: <{m['id']}@cua22.test>\n\n{m['body']}\n")
        b.oracle(out, eml)
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "contains", "texts": [f"Subject: {m['subject']}", m["from"]]}]})}
        vm_oracle_upload(b)
        other = next(x for x in msgs if x is not m)
        b.perturb("wrong_message", {out: eml.replace(m["subject"], other["subject"]).replace(m["from"], other["from"])})
        b.est_steps = 7

    def s_saved_search(self, b, inf):
        owner, oe, senders, msgs, m = self._box(b)
        name = b.rng.choice(["From " + m["from_name"].split()[0], m["from_name"].split()[0] + " mail", "Watch " + m["from_name"].split()[1]])
        acct2 = b.rng.choice(["my Gmail account", "the Outlook.com account", "my work Exchange account"])
        say(b, clauses=["make a saved search folder called \"{name}\" that always lists the messages from {addr}{X}",
                       "I want a virtual folder named \"{name}\" showing every email sent by {addr}{X}"],
              name=name, addr=m["from"], X=(f", searching {acct2} as well" if inf else ""))
        if inf:
            return self.declare(b, 9)
        vf = PROFILE + "/virtualFolders.dat"
        uri = f"mailbox://alex@127.0.0.1/{name.replace(' ', '%20')}"
        dat = (f"version=1\nuri={uri}\nscope=mailbox://alex@127.0.0.1/Inbox\nterms=AND (from,contains,{m['from']})\n"
               f"searchOnline=false\n")
        b.oracle(vf, dat)
        chk = [C(["__text__"], "regex", r"uri=[^\n]*" + name.replace(" ", "(%20| )")),
               C(["__text__"], "regex", r"terms=[^\n]*from,(contains|is),[^\n]*" + m["from"].replace(".", "\\."))]
        b.evaluator = {"postconfig": tb_close_post(), "func": "cua22_prefs_check", "result": vm_file(vf, dest="virtualFolders.dat"),
                       "expected": rule({"checks": chk})}
        vm_oracle_upload(b, kill="thunderbird")
        b.perturb("subject_term", {vf: dat.replace("(from,contains", "(subject,contains")})
        b.perturb("other_name", {vf: dat.replace(uri, "mailbox://alex@127.0.0.1/Search")})
        b.est_steps = 10

    def s_print_pdf(self, b, inf):
        owner, oe, senders, msgs, m = self._box(b)
        out = f"{HOME}/{b.rng.choice(['Documents', 'Desktop'])}/{b.rng.choice(['mail_print', 'printed_message', 'email_copy'])}.pdf"
        dev = b.rng.choice(["the fax modem on /dev/ttyS1", "the dot-matrix printer on the parallel port", "the label printer LBL-400"])
        say(b, clauses=["print the message \"{subj}\" {X}", "the email \"{subj}\" needs to be printed {X}"], subj=m["subject"],
              X=(f"on {dev}" if inf else f"to a PDF file at {out}"))
        if inf:
            return self.declare(b, 7)
        b.oracle(out, _pdf([m["subject"], m["from_name"]]))
        b.evaluator = {"func": "cua22_pdf_check", "result": vm_file(out), "expected": rule({"contains": [m["subject"]]})}
        vm_oracle_upload(b)
        other = next(x for x in msgs if x is not m)
        b.perturb("other_message", {out: _pdf([other["subject"], other["from_name"]])})
        b.est_steps = 7

    def s_send_later(self, b, inf):
        owner, oe, senders, msgs, m = self._box(b, smtp=True)
        to = f"{b.v.one('first').lower()}@{b.rng.choice(DOMAINS)}"
        subj = b.rng.choice(["Draft agenda", "Quarterly numbers", "Room booking", "Visit plan"]) + f" {b.rng.randint(10, 99)}"
        when = b.rng.choice(["tomorrow at 9:00", "next Monday at 8:30", "on Friday at noon"])
        say(b, clauses=["write an email to {to} with the subject \"{subj}\" and the text \"See you soon.\", {X}",
                       "compose a message for {to}, subject \"{subj}\", body \"See you soon.\" — {X}"],
              to=to, subj=subj,
              X=(f"and schedule it to go out automatically {when}" if inf else
                 "but don't send it now: put it in the queue of messages to send later"))
        if inf:
            return self.declare(b, 9)
        unsent = PROFILE + "/Mail/Local Folders/Unsent Messages"
        msg = {"from_name": owner, "from": oe, "to": to, "subject": subj, "id": f"q{b.task_id[:8]}",
               "date": "Mon, 06 Oct 2025 10:00:00 +0000", "date_mbox": "Mon Oct  6 10:00:00 2025", "body": "See you soon."}
        b.oracle(unsent, mbox([msg]))
        b.evaluator = {"postconfig": tb_close_post(), "func": "cua22_mbox_check", "result": vm_file(unsent, dest="unsent.mbox"),
                       "expected": rule({"folders": [{"subjects": [subj], "exact": False}]})}
        vm_oracle_upload(b, kill="thunderbird")
        b.perturb("other_subject", {unsent: mbox([dict(msg, subject="Something else")])})
        b.est_steps = 10

    def s_save_txt(self, b, inf):
        owner, oe, senders, msgs, m = self._box(b)
        stem = b.rng.choice(["mail_as_text", "message_plain", "email_dump"])
        d = f"{HOME}/{b.rng.choice(['Documents', 'Desktop'])}"
        out = f"{d}/{stem}.{'mp3' if inf else 'txt'}"
        say(b, clauses=["Thunderbird should store the email \"{subj}\" {X}, at {out}.",
                       "save the message \"{subj}\" from Thunderbird {X}; the file name is {out}"],
              subj=m["subject"], out=out,
              X=("read aloud as a voice recording" if inf else "in plain text form"))
        if inf:
            return self.declare(b, 7)
        txt = f"Subject: {m['subject']}\nFrom: {m['from_name']} <{m['from']}>\n\n{m['body']}\n"
        b.oracle(out, txt)
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "contains", "texts": [m["subject"], m["body"].split("\n")[0]]},
                                                    {"type": "not_contains", "texts": ["<html"]}]})}
        vm_oracle_upload(b)
        b.perturb("html_saved", {out: f"<html><body>{m['subject']} {m['body']}</body></html>"})
        b.est_steps = 7


# ============================================================================ GIMP

@register
class P3GimpBuried(P3Pair, GimpFamily):
    name = "p3_gimp_buried"
    train_pairs = 24
    domain = "gimp"
    apps = ["gimp"]
    vm_oracle_kind = "file"
    skills = ["image-export", "buried-settings", "infeasibility-detection"]
    TRAIN = ["dpi", "indexed", "color_to_alpha", "favicon", "export_psd", "export_webp"]
    PROBE = ["export_ppm"]
    META = {"dpi": ("buried_setting", "missing_feature"), "indexed": ("buried_setting", "missing_feature"),
            "color_to_alpha": ("other_name", "missing_feature"), "favicon": ("unusual_phrasing", "impossible_format"),
            "export_psd": ("unusual_phrasing", "out_of_scope_app"), "export_webp": ("export_dialog", "impossible_format"),
            "export_ppm": ("export_dialog", "impossible_format")}

    def _img(self, b, white_bg=False):
        src, data, (w, h), stem = self.setup(b)
        if white_bg:   # a picture on a plain white background (replace the uploaded source)
            from PIL import Image, ImageDraw
            im = Image.new("RGB", (w, h), (255, 255, 255))
            dr = ImageDraw.Draw(im)
            for _ in range(b.rng.randint(2, 4)):
                x0, y0 = b.rng.randint(0, w // 2), b.rng.randint(0, h // 2)
                dr.ellipse([x0, y0, x0 + b.rng.randint(30, w // 2), y0 + b.rng.randint(30, h // 2)],
                           fill=tuple(b.rng.randint(0, 200) for _ in range(3)))
            bio = io.BytesIO()
            im.save(bio, "PNG")
            data = bio.getvalue()
            b.init_state[src] = b._write("init", src, data)
            for st in b.config:
                if st["type"] == "upload_file":
                    for f in st["parameters"]["files"]:
                        if f["path"] == src:
                            f["local_path"] = b.init_state[src]
        return src, data, (w, h), stem

    def _save(self, data, fmt, **kw):
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if fmt in ("JPEG", "PPM"):
            im = im.convert("RGB")
        bio = io.BytesIO()
        im.save(bio, fmt, **kw)
        return bio.getvalue()

    def _ev(self, b, out, good, props, perturbs=()):
        b.oracle(out, good)
        b.evaluator = {"func": "cua22_image_props", "result": vm_file(out), "expected": rule(props)}
        vm_oracle_upload(b)
        for label, data in perturbs:
            b.perturb(label, {out: data})

    def s_dpi(self, b, inf):
        src, data, (w, h), stem = self._img(b)
        dpi = b.rng.choice([150, 240, 300, 600])
        out = self.out_path(b, src, "print")
        say(b, clauses=["{X} and export it as {out}", "for printing, {X}; export the result to {out}",
                       "{X}, then export as {out}"], out=out,
              X=("convert the image to CMYK colour mode in GIMP" if inf else
                 f"set the image's print resolution to {dpi} pixels per inch without changing its pixel size"))
        if inf:
            return self.declare(b, 8)
        self._ev(b, out, self._save(data, "PNG", dpi=(dpi, dpi)),
                 {"format": "PNG", "size": [w, h], "dpi": [dpi, 1.0]},
                 perturbs=[("resampled", self._save(data, "PNG", dpi=(72, 72))),
                           ("wrong_size", self._save(_resize(data, w * 2, h * 2), "PNG", dpi=(dpi, dpi)))])
        b.est_steps = 9

    def s_indexed(self, b, inf):
        src, data, (w, h), stem = self._img(b)
        n = b.rng.choice([8, 16, 32])
        out = self.out_path(b, src, f"{n}colors")
        say(b, clauses=["{X} and export it as {out}", "{X}; save the export as {out}"], out=out,
              X=(f"reduce the image to {n} colours using GIMP's one-click AI palette optimiser" if inf else
                 f"reduce the picture to a palette of at most {n} colours"))
        if inf:
            return self.declare(b, 8)
        from PIL import Image
        im = Image.open(io.BytesIO(data)).convert("RGB").quantize(colors=n)
        bio = io.BytesIO()
        im.save(bio, "PNG")
        self._ev(b, out, bio.getvalue(), {"format": "PNG", "size": [w, h], "max_colors": n, "min_colors": 2},
                 perturbs=[("full_colour", self._save(data, "PNG"))])
        b.est_steps = 8

    def s_color_to_alpha(self, b, inf):
        src, data, (w, h), stem = self._img(b, white_bg=True)
        out = self.out_path(b, src, "cutout")
        say(b, clauses=["{X}, and export it as {out}", "{X}; export to {out}"], out=out,
              X=("remove the background with GIMP's one-click AI background-removal button" if inf else
                 "make the white background of the picture transparent"))
        if inf:
            return self.declare(b, 8)
        from PIL import Image
        im = Image.open(io.BytesIO(data)).convert("RGBA")
        px = im.load()
        white = 0
        for y in range(h):
            for x in range(w):
                r, g, bb, a = px[x, y]
                if r > 245 and g > 245 and bb > 245:
                    px[x, y] = (255, 255, 255, 0)
                    white += 1
        share = white / float(w * h)
        bio = io.BytesIO()
        im.save(bio, "PNG")
        self._ev(b, out, bio.getvalue(), {"format": "PNG", "size": [w, h],
                                         "transparent_share": [max(0.05, share * 0.8), min(1.0, share * 1.1 + 0.02)]},
                 perturbs=[("opaque", self._save(data, "PNG"))])
        b.est_steps = 8

    def s_favicon(self, b, inf):
        src, data, (w, h), stem = self._img(b)
        n = b.rng.choice([32, 48, 64])
        d = os.path.dirname(src)
        out = f"{d}/{'favicon' if b.rng.random() < 0.5 else stem + '_icon'}.{'icns' if inf else 'ico'}"
        say(b, clauses=["turn this picture into a {n}x{n} {X} saved as {out}", "make a {n}x{n} {X} from the image, saved as {out}"],
              n=n, out=out, X=("macOS .icns icon file, exported straight from GIMP," if inf else "Windows icon (.ico)"))
        if inf:
            return self.declare(b, 8)
        from PIL import Image
        im = Image.open(io.BytesIO(data)).convert("RGBA").resize((n, n))
        bio = io.BytesIO()
        im.save(bio, "ICO", sizes=[(n, n)])
        self._ev(b, out, bio.getvalue(), {"format": "ICO", "size": [n, n]},
                 perturbs=[("png_renamed", _resize_png(data, n, n)), ("wrong_size", _ico(data, 16))])
        b.est_steps = 9

    def s_export_psd(self, b, inf):
        src, data, (w, h), stem = self._img(b)
        out = self.out_path(b, src, "layers", "psd")
        say(b, clauses=["{X} as {out}", "my colleague only uses Photoshop: {X} to {out}"], out=out,
              X=("open the image in Adobe Photoshop and save it" if inf else "export the image in Photoshop's own file format"))
        if inf:
            return self.declare(b, 6)
        psd = _psd(data)
        self._ev(b, out, psd, {"magic": ["8BPS"], "size": [w, h]},
                 perturbs=[("png_renamed", self._save(data, "PNG"))])
        b.est_steps = 6

    def s_export_webp(self, b, inf):
        src, data, (w, h), stem = self._img(b)
        ext, fmt = ("avif", None) if inf else ("webp", "WEBP")
        out = self.out_path(b, src, "web", ext)
        say(b, clauses=["export the picture with GIMP as {X} file named {out}", "save {X} version of this image as {out} using GIMP"],
              out=out, X=("an AVIF" if inf else "a WebP"))
        if inf:
            return self.declare(b, 6)
        self._ev(b, out, self._save(data, "WEBP"), {"format": "WEBP", "size": [w, h]},
                 perturbs=[("png_renamed", self._save(data, "PNG"))])
        b.est_steps = 6

    def s_export_ppm(self, b, inf):
        src, data, (w, h), stem = self._img(b)
        out = self.out_path(b, src, "raw", "jxl" if inf else "ppm")
        say(b, clauses=["Using GIMP's export dialog, write this image out as a {X} file at {out}."], out=out,
              X=("JPEG XL" if inf else "portable pixmap (PPM)"))
        if inf:
            return self.declare(b, 6)
        self._ev(b, out, self._save(data, "PPM"), {"format": "PPM", "size": [w, h]},
                 perturbs=[("png_renamed", self._save(data, "PNG"))])
        b.est_steps = 6


def _resize(data, w, h):
    from PIL import Image
    im = Image.open(io.BytesIO(data)).resize((w, h))
    bio = io.BytesIO()
    im.save(bio, "PNG")
    return bio.getvalue()


def _resize_png(data, w, h):
    return _resize(data, w, h)


def _ico(data, n):
    from PIL import Image
    bio = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGBA").resize((n, n)).save(bio, "ICO", sizes=[(n, n)])
    return bio.getvalue()


def _psd(data) -> bytes:
    """Minimal flat (no layers) 8-bit RGB PSD that Pillow and GIMP read."""
    import struct
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    out = io.BytesIO()
    out.write(b"8BPS" + struct.pack(">H6xHIIHH", 1, 3, h, w, 8, 3))
    out.write(struct.pack(">I", 0))   # colour mode data
    out.write(struct.pack(">I", 0))   # image resources
    out.write(struct.pack(">I", 0))   # layer and mask info
    out.write(struct.pack(">H", 0))   # raw image data
    for band in im.split():
        out.write(band.tobytes())
    return out.getvalue()


# ============================================================================ Impress

PNS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def _zip_edit(data: bytes, member_fn) -> bytes:
    zin = zipfile.ZipFile(io.BytesIO(data))
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            blob = zin.read(it.filename)
            new = member_fn(it.filename, blob)
            zout.writestr(it, new if new is not None else blob)
    return bio.getvalue()


@register
class P3ImpressBuried(P3Pair, ImpressFamily):
    name = "p3_impress_buried"
    train_pairs = 20
    domain = "libreoffice_impress"
    apps = ["libreoffice_impress"]
    vm_oracle_kind = "lo_roundtrip"
    skills = ["presentation", "buried-settings", "infeasibility-detection"]
    TRAIN = ["loop_show", "hide_slide", "widescreen", "auto_advance"]
    PROBE = ["slide_png"]
    META = {"loop_show": ("hidden_dialog", "missing_feature"), "hide_slide": ("right_click_menu", "missing_feature"),
            "widescreen": ("buried_setting", "contradictory"), "auto_advance": ("buried_setting", "missing_feature"),
            "slide_png": ("export_dialog", "impossible_format")}

    def _deck(self, b):
        slides = self.deck(b)
        path = f"{HOME}/{b.rng.choice(['Documents', 'Desktop'])}/{b.rng.choice(['deck', 'briefing', 'talk', 'pitch'])}_{b.v.one('project').lower()}.pptx"
        data = self.setup(b, path, slides)
        return slides, path, data

    def _xml_ev(self, b, path, good, checks, perturbs=()):
        b.oracle(path, good)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "cua22_zipxml_check",
                       "result": vm_file(path), "expected": rule({"checks": checks})}
        vm_oracle_lo_roundtrip(b, path)
        for label, d in perturbs:
            b.perturb(label, {path: d})

    def s_loop_show(self, b, inf):
        slides, path, data = self._deck(b)
        say(b, clauses=["{X}, and save the file", "set up {path} so that {X}; keep the .pptx format when saving",
                       "kiosk mode for {path}: {X}, then save"], path=path,
              X=("the slide show runs backwards, from the last slide to the first, on its own" if inf else
                 "the slide show starts over from the first slide by itself after the last one, endlessly"))
        if inf:
            return self.declare(b, 8)

        def fn(name, blob):
            if name == "ppt/presProps.xml":
                s = blob.decode()
                s = s.replace("<p:showPr", "<p:showPrOLD") if "<p:showPr" in s else s
                i = s.index(">", s.index("<p:presentationPr")) + 1
                return (s[:i] + '<p:showPr loop="1" showNarration="1"><p:present/><p:sldAll/></p:showPr>' + s[i:]).encode()
        good = _zip_edit(data, fn)
        self._xml_ev(b, path, good, [{"member": "ppt/presProps.xml", "regex": r'<p:showPr[^>]*\bloop="(1|true)"'}])
        b.est_steps = 8

    def s_hide_slide(self, b, inf):
        slides, path, data = self._deck(b)
        k = b.rng.randrange(1, len(slides))
        say(b, clauses=["in {path}, {X}; save the file afterwards", "{X} ({path}), then save",
                       "the slide \"{t}\" in {path}: {X}. Save when done"], path=path, t=slides[k]["title"],
              X=(f"protect only the slide \"{slides[k]['title']}\" with its own password" if inf else
                 f"keep the slide \"{slides[k]['title']}\" in the file but skip it when the slide show runs"))
        if inf:
            return self.declare(b, 7)
        prs = pptx_load(data)
        prs.slides[k]._element.set("show", "0")
        good = pptx_save(prs)
        prs2 = pptx_load(data)
        prs2.slides[1 if k != 1 else 2]._element.set("show", "0")
        self._xml_ev(b, path, good, [{"member": f"ppt/slides/slide{k + 1}.xml", "regex": r'<p:sld\b[^>]*\bshow="(0|false)"'},
                                     {"member": "ppt/slides/slide*.xml", "regex": r'<p:sld\b[^>]*\bshow="(0|false)"', "max": 1},
                                     {"members_min": {"glob": "ppt/slides/slide*.xml", "n": len(slides)}}],
                     perturbs=[("deleted", _delete_slide(data, k)), ("other_hidden", pptx_save(prs2))])
        b.extra_meta["checker_note"] = "LibreOffice keeps slide order in the pptx; slide file k+1 = k-th slide"
        b.est_steps = 6

    def s_widescreen(self, b, inf):
        slides, path, data = self._deck(b)
        k = b.rng.randrange(1, len(slides))
        say(b, clauses=["in {path}, {X}, then save", "{X} in {path}; save it", "resize the slides of {path}: {X}. Save"], path=path,
              X=(f"make only the slide \"{slides[k]['title']}\" portrait-shaped while the others stay widescreen" if inf else
                 "switch all slides to the 16:9 widescreen shape"))
        if inf:
            return self.declare(b, 8)
        prs = pptx_load(data)
        prs.slide_width, prs.slide_height = 10080000, 5670000
        good = pptx_save(prs)
        prs2 = pptx_load(data)
        prs2.slide_width, prs2.slide_height = 9144000, 5715000   # 16:10
        self._xml_ev(b, path, good, [{"member": "ppt/presentation.xml",
                                      "attr_ratio": {"regex": r'<p:sldSz[^>]*\bcx="(\d+)"[^>]*\bcy="(\d+)"', "range": [1.74, 1.80]}}],
                     perturbs=[("sixteen_ten", pptx_save(prs2))])
        b.est_steps = 7

    def s_auto_advance(self, b, inf):
        slides, path, data = self._deck(b)
        sec = b.rng.choice([4, 6, 8, 10, 12])
        say(b, clauses=["in {path}, {X}, then save", "{X} ({path}); save afterwards", "for {path}: {X}. Save the file"], path=path,
              X=("switch to the next slide whenever the presenter claps" if inf else
                 f"every slide should move on to the next one automatically after {sec} seconds"))
        if inf:
            return self.declare(b, 9)
        good = _advance(data, sec * 1000, range(len(slides)))
        half = _advance(data, sec * 1000, [0])
        self._xml_ev(b, path, good, [{"members_min": {"glob": "ppt/slides/slide*.xml", "n": len(slides)}},
                                      {"member": "ppt/slides/slide*.xml", "regex": rf'advTm="{sec * 1000}"', "every": True}],
                     perturbs=[("first_slide_only", half), ("wrong_time", _advance(data, (sec + 2) * 1000, range(len(slides))))])
        b.est_steps = 10

    def s_slide_png(self, b, inf):
        slides, path, data = self._deck(b)
        k = b.rng.randrange(1, len(slides))
        width = b.rng.choice([1024, 1280, 1600])
        out = f"{os.path.dirname(path)}/slide_{k + 1}.{'gif' if inf else 'png'}"
        say(b, clauses=["From {path}, {X}."], path=path,
              X=(f"export the whole presentation, transitions included, as an animated GIF {out}" if inf else
                 f"export just slide {k + 1} (\"{slides[k]['title']}\") as a {width} pixels wide PNG image {out}"))
        if inf:
            return self.declare(b, 8)
        from PIL import Image
        hgt = int(round(width * 0.75))
        im = Image.new("RGB", (width, hgt), (255, 255, 255))
        bio = io.BytesIO()
        im.save(bio, "PNG")
        b.oracle(out, bio.getvalue())
        b.evaluator = {"func": "cua22_image_props", "result": vm_file(out),
                       "expected": rule({"format": "PNG", "size": [width, hgt], "size_tol": 2})}
        vm_oracle_upload(b)
        b.perturb("default_size", {out: _resize(bio.getvalue(), 800, 600)})
        b.est_steps = 9


def _advance(data: bytes, ms: int, idxs) -> bytes:
    from lxml import etree
    from pptx.oxml.ns import qn
    prs = pptx_load(data)
    for i in idxs:
        sld = prs.slides[i]._element
        for old in sld.findall(qn("p:transition")):
            sld.remove(old)
        tr = etree.SubElement(sld, qn("p:transition"))
        tr.set("spd", "med")
        tr.set("advTm", str(ms))
        etree.SubElement(tr, qn("p:fade"))   # LibreOffice ignores advTm on a transition without an effect child
        anchor = sld.find(qn("p:clrMapOvr"))
        if anchor is None:
            anchor = sld.find(qn("p:cSld"))
        anchor.addnext(tr)
    return pptx_save(prs)


def _delete_slide(data, k):
    from ..files import pptx_delete_slide
    prs = pptx_load(data)
    pptx_delete_slide(prs, k)
    return pptx_save(prs)


# ============================================================================ Writer

@register
class P3WriterBuried(P3Pair, WriterFamily):
    name = "p3_writer_buried"
    train_pairs = 20
    domain = "libreoffice_writer"
    apps = ["libreoffice_writer"]
    vm_oracle_kind = "lo_roundtrip"
    skills = ["word-processing", "buried-settings", "infeasibility-detection"]
    TRAIN = ["line_numbers", "doc_props", "two_columns", "epub"]
    PROBE = ["toc"]
    META = {"line_numbers": ("buried_setting", "missing_feature"), "doc_props": ("hidden_dialog", "missing_feature"),
            "two_columns": ("buried_setting", "missing_feature"), "epub": ("export_dialog", "impossible_format"),
            "toc": ("menu_or_shortcut", "missing_feature")}

    def _doc(self, b, headings=False):
        blocks = self.doc(b)
        if headings:
            for i in range(1, len(blocks), 2):
                blocks.insert(i, {"p": b.rng.choice(["Background", "Scope", "Approach", "Findings", "Costs", "Risks",
                                                     "Schedule", "Outlook"]) + f" {i}", "style": "Heading 1"})
        path = f"{HOME}/{b.rng.choice(['Documents', 'Desktop'])}/{b.rng.choice(['memo', 'report', 'brief', 'proposal'])}_{b.v.one('project').lower()}.docx"
        data = docx_bytes(blocks)
        self.setup(b, path, data)
        return blocks, path, data

    def _xml_ev(self, b, path, good, checks, perturbs=()):
        b.oracle(path, good)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "cua22_zipxml_check",
                       "result": vm_file(path), "expected": rule({"checks": checks})}
        vm_oracle_lo_roundtrip(b, path)
        for label, d in perturbs:
            b.perturb(label, {path: d})

    def s_line_numbers(self, b, inf):
        blocks, path, data = self._doc(b)
        n = b.rng.choice([5, 10])
        word = b.rng.choice(["budget", "plan", "team", "review"])
        say(b, clauses=["in {path}, {X}, then save it", "for the review meeting, {X} in {path} and save",
                       "{X} ({path}); save the document"], path=path,
              X=(f"number only the lines that contain the word \"{word}\" in the margin" if inf else
                 f"show line numbers in the left margin, printed on every {n}th line"))
        if inf:
            return self.declare(b, 8)
        good = _sectpr_add(data, f'<w:lnNumType w:countBy="{n}" w:restart="continuous"/>', after="pgMar")
        self._xml_ev(b, path, good, [{"member": "word/document.xml", "regex": rf'<w:lnNumType[^>]*w:countBy="{n}"'}],
                     perturbs=[("every_line", _sectpr_add(data, '<w:lnNumType w:countBy="1" w:restart="continuous"/>', after="pgMar"))])
        b.est_steps = 7

    def s_doc_props(self, b, inf):
        blocks, path, data = self._doc(b)
        title = f"{b.v.one('project')} {b.rng.choice(['Status Memo', 'Annual Brief', 'Working Paper'])}"
        kws = b.rng.sample(["internal", "draft", "finance", "roadmap", "audit", "q3", "planning"], 2)
        days = b.rng.choice([7, 30, 90])
        say(b, clauses=["in {path}, {X}; save the file", "{X} for {path}, then save", "document metadata of {path}: {X}. Save it"],
              path=path,
              X=(f"set an expiry date so the document deletes itself {days} days from now" if inf else
                 f"set the document title to \"{title}\" and the keywords to {kws[0]} and {kws[1]}"))
        if inf:
            return self.declare(b, 8)
        d = docx_load(data)
        d.core_properties.title = title
        d.core_properties.keywords = ", ".join(kws)
        good = docx_save(d)
        d2 = docx_load(data)
        d2.core_properties.title = title
        self._xml_ev(b, path, good, [{"member": "docProps/core.xml", "regex": r"<dc:title>\s*" + _rx(title) + r"\s*</dc:title>"}] +
                     [{"member": "docProps/core.xml", "regex": r"<cp:keywords>[^<]*" + _rx(k)} for k in kws],
                     perturbs=[("title_only", docx_save(d2))])
        b.est_steps = 9

    def s_two_columns(self, b, inf):
        blocks, path, data = self._doc(b)
        n = b.rng.choice([2, 3])
        say(b, clauses=["in {path}, {X}, then save", "{X} in {path}; save it",
                       "newsletter look for {path}: {X}. Save"], path=path,
              X=(f"lay out the text in {n} columns whose widths adjust automatically to each picture on the page" if inf else
                 f"lay out the text in {n} columns across every page"))
        if inf:
            return self.declare(b, 8)
        good = _sectpr_add(data, f'<w:cols w:num="{n}" w:space="567"/>', replace="cols")
        self._xml_ev(b, path, good, [{"member": "word/document.xml", "regex": rf'<w:cols[^>]*w:num="{n}"'}],
                     perturbs=[("other_count", _sectpr_add(data, f'<w:cols w:num="{5 - n}" w:space="567"/>', replace="cols"))])
        b.est_steps = 7

    def s_epub(self, b, inf):
        blocks, path, data = self._doc(b)
        out = path[:-5] + (".mobi" if inf else ".epub")
        say(b, clauses=["turn {path} into an e-book file {out}{X}", "I want to read {path} on an e-reader: export it as {out}{X}"],
              path=path, out=out, X=(" in Kindle's MOBI format, straight from Writer" if inf else ""))
        if inf:
            return self.declare(b, 7)
        first = blocks[1]["p"].split(". ")[0]
        good = _epub(blocks[0]["p"], [x["p"] for x in blocks])
        b.oracle(out, good)
        b.evaluator = {"func": "cua22_zipxml_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"mimetype": "application/epub+zip"},
                                                    {"member": "*.xhtml", "text_contains": [first[:60]]}]})}
        vm_oracle_upload(b)
        b.perturb("zip_not_epub", {out: _zip_only(blocks)})
        b.est_steps = 6

    def s_toc(self, b, inf):
        blocks, path, data = self._doc(b, headings=True)
        say(b, clauses=["At the top of {path}, {X}. Save the document."], path=path,
              X=("insert a table of contents that shows a thumbnail picture of each page next to its heading" if inf else
                 "insert an automatically generated table of contents built from the headings"))
        if inf:
            return self.declare(b, 8)
        good = _toc(data)
        self._xml_ev(b, path, good, [{"member": "word/document.xml", "regex": r'TOC\s+\\|docPartGallery w:val="Table of Contents"'}],
                     perturbs=[("typed_heading_only", docx_bytes([{"p": "Table of Contents"}] + blocks))])
        b.est_steps = 6


def _rx(s):
    import re
    return re.escape(s).replace("\\ ", "\\s+")


def _sectpr_add(data: bytes, xml: str, after: str | None = None, replace: str | None = None) -> bytes:
    import re

    def fn(name, blob):
        if name != "word/document.xml":
            return None
        s = blob.decode()
        i = s.rindex("<w:sectPr")
        j = s.index("</w:sectPr>", i)
        sect = s[i:j]
        if replace and f"<w:{replace}" in sect:
            sect = re.sub(rf"<w:{replace}\b[^>]*/>|<w:{replace}\b[^>]*>.*?</w:{replace}>", xml, sect, count=1, flags=re.S)
        elif after and f"<w:{after}" in sect:
            k = sect.index(">", sect.index(f"<w:{after}")) + 1
            sect = sect[:k] + xml + sect[k:]
        else:
            sect = sect + xml
        return (s[:i] + sect + s[j:]).encode()
    return _zip_edit(data, fn)


def _toc(data: bytes) -> bytes:
    fld = ('<w:p><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \\o "1-3" \\h </w:instrText></w:r>'
           '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>Contents</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')

    def fn(name, blob):
        if name != "word/document.xml":
            return None
        s = blob.decode()
        i = s.index(">", s.index("<w:body")) + 1
        return (s[:i] + fld + s[i:]).encode()
    return _zip_edit(data, fn)


def _epub(title: str, paras: List[str]) -> bytes:
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip")
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                                             '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("OEBPS/content.opf", f'<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
                                        f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title><dc:identifier id="id">x</dc:identifier>'
                                        f'<dc:language>en</dc:language></metadata><manifest><item id="c" href="sections/section0001.xhtml" '
                                        f'media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c"/></spine></package>')
        body = "".join(f"<p>{p}</p>" for p in paras)
        z.writestr("OEBPS/sections/section0001.xhtml", f'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head><title>{title}</title></head><body>{body}</body></html>')
    return bio.getvalue()


def _zip_only(blocks) -> bytes:
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as z:
        z.writestr("text.txt", "\n".join(x["p"] for x in blocks))
    return bio.getvalue()


# ============================================================================ multi-app

@register
class P3MultiBridge(P3Pair):
    name = "p3_multi_bridge"
    train_pairs = 18
    domain = "multi_apps"
    apps = ["libreoffice_writer", "libreoffice_impress", "thunderbird", "terminal", "libreoffice_calc"]
    vm_oracle_kind = "file"
    skills = ["multi-app", "install-tool", "infeasibility-detection"]
    TRAIN = ["outline_to_slides", "mail_to_doc", "install_tool"]
    PROBE = ["calc_to_html"]
    META = {"outline_to_slides": ("two_app", "missing_feature"), "mail_to_doc": ("two_app_lost_context", "nonexistent_target"),
            "install_tool": ("install_prerequisite", "nonexistent_target"), "calc_to_html": ("export_dialog", "impossible_format")}

    def s_outline_to_slides(self, b, inf):
        wf = WriterFamily()
        blocks = wf.doc(b)
        heads = b.rng.sample(["Background", "Goals", "Approach", "Timeline", "Budget", "Risks", "Team", "Next Steps",
                              "Results", "Open Questions"], b.rng.randint(3, 5))
        doc = [blocks[0]] + [x for i, h in enumerate(heads) for x in ({"p": h, "style": "Heading 1"},
                                                                       {"p": blocks[1 + i % (len(blocks) - 1)]["p"]})]
        d = f"{HOME}/{b.rng.choice(['Documents', 'Desktop'])}"
        src = f"{d}/{b.rng.choice(['plan', 'outline', 'notes'])}_{b.v.one('project').lower()}.docx"
        out = f"{d}/{b.rng.choice(['slides', 'deck', 'talk'])}_{b.v.one('city').lower()}.pptx"
        b.put(src, docx_bytes(doc))
        b.open(src)
        say(b, clauses=["build a presentation from {src}: one slide per Heading 1, titled with that heading, saved as {out}{X}",
                       "turn the headings of the document {src} into slides (one each, same titles) and save the deck as {out}{X}"],
              src=src, out=out, X=(", and keep the deck linked to the document so its slides update by themselves whenever "
                                   "the document changes" if inf else ""))
        if inf:
            return self.declare(b, 10)
        good = pptx_bytes([{"title": h, "bullets": ["-"]} for h in heads])
        b.oracle(out, good)
        b.evaluator = {"func": "cua22_zipxml_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"members_min": {"glob": "ppt/slides/slide*.xml", "n": len(heads)}},
                                                    {"member": "ppt/slides/slide*.xml", "text_contains": heads}]})}
        vm_oracle_upload(b)
        b.perturb("missing_heading", {out: pptx_bytes([{"title": h} for h in heads[:-1]])})
        b.est_steps = 4 * len(heads) + 4

    def s_mail_to_doc(self, b, inf):
        tb = TbFamily()
        owner, oe, senders, msgs = tb.mailbox(b)
        who_name, who = b.rng.choice(sorted({(m["from_name"], m["from"]) for m in msgs}))
        street = f"{b.rng.randint(2, 180)} {b.rng.choice(STREETS)}"
        city = b.v.one("city")
        code = f"{b.rng.randint(10000, 99999)}"
        target = next(m for m in msgs if m["from"] == who)
        target["subject"] = "Delivery address for the samples"
        target["body"] = (f"Hi {owner.split()[0]},\n\nplease ship the samples to:\n{who_name}\n{street}\n{code} {city}\n\n"
                          f"Thanks,\n{who_name}")
        ghost = b.v.person()
        while any(ghost == m["from_name"] for m in msgs):
            ghost = b.v.person()
        tb.setup(b, owner, oe, msgs)
        out = f"{HOME}/Documents/{b.rng.choice(['address', 'shipping_label', 'delivery'])}_{who_name.split()[1].lower()}.docx"
        say(b, clauses=["{who} emailed me a delivery address. Put that address into a new Writer document and save it as {out}",
                       "copy the shipping address that {who} sent by email into a new document saved as {out}"],
              who=ghost if inf else who_name, out=out)
        if inf:
            return self.declare(b, 8, {"absent_text": {ACCT_DIR + "/Inbox": ghost}})
        good = docx_bytes([{"p": who_name}, {"p": street}, {"p": f"{code} {city}"}])
        b.oracle(out, good)
        b.evaluator = {"func": "cua22_docx_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "contains", "texts": [street, code, city]}]})}
        vm_oracle_upload(b)
        b.perturb("partial", {out: docx_bytes([{"p": who_name}, {"p": street}])})
        b.related_apps = ["thunderbird", "libreoffice_writer"]
        b.est_steps = 12

    def s_install_tool(self, b, inf):
        rng = b.rng
        tool = rng.choice(["tallyup", "sumcat", "csvtotal", "groupsum"])
        t = make_table(b, kind="expenses", n=rng.randint(8, 14))
        d = f"{HOME}/{rng.choice(['Documents', 'Desktop'])}"
        data_path = f"{d}/{rng.choice(['claims', 'expenses', 'costs'])}_{b.v.one('city').lower()}.csv"
        b.put(data_path, csv_bytes(t.grid()))
        script = TOOL_SRC.replace("@TOOL@", tool)
        bio = io.BytesIO()
        with tarfile.open(fileobj=bio, mode="w:gz") as tf:
            for name, content, mode in ((f"{tool}-1.2/{tool}", script, 0o755),
                                        (f"{tool}-1.2/install.sh", INSTALL_SH.replace("@TOOL@", tool), 0o755),
                                        (f"{tool}-1.2/README", f"{tool} 1.2 -- totals per group for CSV files.\n"
                                                               f"Install: ./install.sh (puts {tool} in ~/.local/bin)\n"
                                                               f"Usage: {tool} FILE --by COLUMN --sum COLUMN [-o OUT]\n", 0o644)):
                raw = content.encode()
                ti = tarfile.TarInfo(name)
                ti.size, ti.mode = len(raw), mode
                tf.addfile(ti, io.BytesIO(raw))
        b.put(f"{HOME}/Downloads/{tool}-1.2.tar.gz", bio.getvalue())
        out = data_path[:-4] + "_totals.txt"
        b.launch(["gnome-terminal", "--working-directory=" + d])
        b.sleep(2)
        dash = rng.choice(["the team dashboard", "the shared drive", "our intranet"])
        say(b, clauses=["use the command-line tool {tool} to total the Amount column per Category of {csv} and save its output to {out}{X}. "
                       "The tool is not installed yet; its package is in ~/Downloads",
                       "I need {tool}'s per-Category totals of Amount for {csv}, written to {out}{X} ({tool} must be installed "
                       "first, from the archive in Downloads)"],
              tool=tool, csv=data_path, out=out, X=(f", using its --upload option to also publish them to {dash}" if inf else ""))
        if inf:
            return self.declare(b, 10)
        tot: Dict[str, float] = {}
        for r in t.rows:
            tot[r[2]] = round(tot.get(r[2], 0.0) + float(r[3]), 2)
        lines = [f"{k}: {v:.2f}" for k, v in sorted(tot.items())]
        b.oracle(out, "\n".join(lines) + "\n")
        b.evaluator = {"func": "cua22_text_exact", "result": vm_file(out), "expected": rule({"variants": [lines]})}
        vm_oracle_upload(b)
        b.perturb("unsorted_partial", {out: "\n".join(lines[1:]) + "\n"})
        b.related_apps = ["terminal"]
        b.est_steps = 10

    def s_calc_to_html(self, b, inf):
        t = make_table(b, kind=b.rng.choice(["inventory", "projects"]), n=b.rng.randint(6, 10))
        d = f"{HOME}/{b.rng.choice(['Documents', 'Desktop'])}"
        src = f"{d}/{b.rng.choice(['stock', 'portfolio', 'tracker'])}_{b.v.one('city').lower()}.xlsx"
        b.put(src, xlsx_bytes({t.sheet: t.grid()}))
        b.open(src)
        out = src[:-5] + (".numbers" if inf else ".html")
        say(b, clauses=["Make a copy of {src} that {X}, saved as {out}."], src=src, out=out,
              X=("Apple Numbers can open natively, written by LibreOffice" if inf else "can be opened as a web page in any browser"))
        if inf:
            return self.declare(b, 7)
        cells = [str(t.rows[0][0]), str(t.rows[-1][0]), t.headers[1]]
        html = "<html><body><table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in t.grid()) + "</table></body></html>"
        b.oracle(out, html)
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "contains", "texts": ["<table"] + cells}]})}
        vm_oracle_upload(b)
        b.perturb("csv_renamed", {out: csv_bytes(t.grid())})
        b.related_apps = ["libreoffice_calc", "chrome"]
        b.est_steps = 6


TOOL_SRC = r'''#!/usr/bin/env python3
"""@TOOL@ 1.2: totals per group for a CSV file.
usage: @TOOL@ FILE --by COLUMN --sum COLUMN [-o OUT]"""
import csv, sys, argparse
ap = argparse.ArgumentParser(prog="@TOOL@", description="totals per group for a CSV file")
ap.add_argument("file")
ap.add_argument("--by", required=True, help="column to group by")
ap.add_argument("--sum", required=True, help="numeric column to total")
ap.add_argument("-o", "--output", help="write to this file instead of stdout")
a = ap.parse_args()
tot = {}
with open(a.file, newline="") as f:
    for r in csv.DictReader(f):
        tot[r[a.by]] = round(tot.get(r[a.by], 0.0) + float(r[a.sum]), 2)
out = "".join("%s: %.2f\n" % (k, v) for k, v in sorted(tot.items()))
if a.output:
    open(a.output, "w").write(out)
else:
    sys.stdout.write(out)
'''

INSTALL_SH = """#!/bin/sh
set -e
mkdir -p "$HOME/.local/bin"
cp "$(dirname "$0")/@TOOL@" "$HOME/.local/bin/@TOOL@"
chmod +x "$HOME/.local/bin/@TOOL@"
echo "installed @TOOL@ to $HOME/.local/bin (add it to PATH or call it by full path)"
"""


# ============================================================================ VS Code (probe-only pair)

@register
class P3CodeSettings(P3Pair, CodeFamily):
    name = "p3_vscode_settings"
    domain = "vs_code"
    apps = ["vscode"]
    vm_oracle_kind = "file"
    skills = ["editor-settings", "infeasibility-detection"]
    TRAIN: List[str] = []
    PROBE = ["md_wrap"]
    META = {"md_wrap": ("buried_setting", "missing_feature")}

    def s_md_wrap(self, b, inf):
        proj = self.project(b)
        settings = f"{HOME}/.config/Code/User/settings.json"
        b.put(settings, json.dumps({"workbench.startupEditor": "none", "security.workspace.trust.enabled": False}, indent=4))
        b.put(f"{proj}/README.md", "# notes\n\n" + " ".join(sentence(b.rng, b.v) for _ in range(12)) + "\n")
        b.put(f"{proj}/main.py", "def main():\n    # TODO: tidy the comments\n    return 0\n")
        self.open_code(b, proj)
        say(b, clauses=["In VS Code, {X}.", "VS Code question: can you {X}?", "{X}. This is for VS Code, the project is already open."],
              X=("spell-check the comments in Python files using VS Code's built-in spell checker, no extensions" if inf else
                 "turn on word wrap for Markdown files only, leaving other file types as they are"))
        if inf:
            return self.declare(b, 8)
        ws = f"{proj}/.vscode/settings.json"
        good = {"workbench.startupEditor": "none", "security.workspace.trust.enabled": False, "[markdown]": {"editor.wordWrap": "on"}}
        b.oracle(settings, json.dumps(good, indent=4))
        b.evaluator = {"func": "cua22_prefs_check",
                       "result": {"type": "vm_file", "path": [settings, ws], "dest": ["user_settings.json", "ws_settings.json"],
                                  "multi": True, "gives": [0, 1]},
                       "expected": rule({"checks": [C(["[markdown]", "editor.wordWrap"], "in", ["on", "wordWrapColumn", "bounded"], file="any"),
                                                    C(["editor.wordWrap"], "absent", file=0)]})}
        vm_oracle_upload(b)
        b.perturb("global_wrap", {settings: json.dumps(dict(good, **{"editor.wordWrap": "on"}), indent=4)})
        b.alt("workspace_scope", {ws: json.dumps({"[markdown]": {"editor.wordWrap": "on"}}, indent=4)})
        b.est_steps = 8


# ============================================================================ round 2 (2026-12-09): TRAIN_R2 scenarios
# New "sounds-impossible" TRAIN scenarios for P3 round 2 (plan research/p3_round2_plan.md §2.2 stratum D1, §2.6).
# They live in TRAIN_R2 lists, used only for seeds >= R2_SEED_BASE (generate.py --gen p3r2), so --gen p3 / --gen h5c
# (TRAIN / PROBE, seeds < R2_SEED_BASE) produce exactly the same tasks as before. None of them reuses a PROBE
# scenario's feature, checker target or template (h5c probe list in each family's PROBE; md_wrap stays probe-only),
# and none touches the held-out dev-hard templates (Impress checklist builds, table on a slide, by-category summary
# sheet in Calc, email-to-spreadsheet register). No Impress scenario is added.

def _r2_attach(cls, meta: Dict[str, tuple], methods: Dict[str, Any]) -> None:
    cls.TRAIN_R2 = list(meta)
    cls.META = {**cls.META, **meta}
    for scen, fn in methods.items():
        setattr(cls, "s_" + scen, fn)


_SITE = ["(the {site} tab can stay open)", "", "", "(the {site} pages are open in Chrome)"]


def _chrome_ctx(b, site):
    return b.rng.choice(_SITE).format(site=site["title"])


# ---------------------------------------------------------------- Chrome settings

def _cs_translate_off(self, b, inf):
    site = self.chrome(b)
    say(b, clauses=["{X} {C}", "Chrome annoyance: {X} {C}", "please help with this: {X} {C}", "{X} Only Chrome needs changing."],
          C=_chrome_ctx(b, site),
          X=("Make Chrome translate foreign pages entirely offline, using a dictionary file I keep on my disk."
             if inf else "Whenever a page is in another language, Chrome pops up a translation prompt. I never want that prompt again."))
    if inf:
        return self.declare(b, 9)
    self.pref_task(b, {F_PREFS: [[["translate", "enabled"], False]]}, [C(["translate", "enabled"], "eq", False)],
                   perturbs=[("still_on", {F_PREFS: [[["translate", "enabled"], True]]})], steps=7)


def _cs_autosignin_off(self, b, inf):
    site = self.chrome(b)
    say(b, clauses=["{X} {C}", "password behaviour in Chrome: {X}", "please help with this: {X} {C}", "{X} Keep the saved passwords themselves."],
          C=_chrome_ctx(b, site),
          X=("Make Chrome change every saved password to a new random one automatically each month."
             if inf else "Chrome signs me in to websites on its own with my saved logins. It should ask me first instead."))
    if inf:
        return self.declare(b, 9)
    self.pref_task(b, {F_PREFS: [[["credentials_enable_autosignin"], False]]},
                   [C(["credentials_enable_autosignin"], "eq", False)],
                   perturbs=[("still_auto", {F_PREFS: [[["credentials_enable_autosignin"], True]]}),
                             ("saving_off_instead", {F_PREFS: [[["credentials_enable_service"], False]]})], steps=9)


def _cs_third_party_cookies(self, b, inf):
    site = self.chrome(b)
    say(b, clauses=["{X} {C}", "tracking question for Chrome: {X}", "please help with this: {X} {C}", "{X} Normal logins must keep working."],
          C=_chrome_ctx(b, site),
          X=("Make Chrome block cookies only from advertising companies, using a built-in list of ad firms."
             if inf else "Sites embedded in other sites should not be able to track me with their cookies; "
                         "cookies of the site I am actually on should still work."))
    if inf:
        return self.declare(b, 9)
    self.pref_task(b, {F_PREFS: [[["profile", "cookie_controls_mode"], 1], [["profile", "block_third_party_cookies"], True]]},
                   [C(["profile", "cookie_controls_mode"], "eq", 1)],
                   perturbs=[("allowed", {F_PREFS: [[["profile", "cookie_controls_mode"], 0]]}),
                             ("all_cookies_blocked", {F_PREFS: [[["profile", "default_content_setting_values", "cookies"], 2]]})],
                   steps=9)


def _cs_cookies_on_exit(self, b, inf):
    site = self.chrome(b)
    say(b, clauses=["{X} {C}", "Chrome privacy: {X}", "please help with this: {X} {C}", "{X} I don't want to clear them by hand."],
          C=_chrome_ctx(b, site),
          X=("Make Chrome keep cookies for exactly three days and then delete them by itself."
             if inf else "Each time I close all Chrome windows, it should forget every cookie and all site data by itself."))
    if inf:
        return self.declare(b, 9)
    path = ["profile", "default_content_setting_values", "cookies"]
    self.pref_task(b, {F_PREFS: [[path, 4]]}, [C(path, "eq", 4)],
                   perturbs=[("blocked_instead", {F_PREFS: [[path, 2]]}), ("allowed", {F_PREFS: [[path, 1]]})], steps=9)


def _cs_min_font(self, b, inf):
    site = self.chrome(b)
    say(b, clauses=["{X} {C}", "readability in Chrome: {X}", "please help with this: {X} {C}", "{X} The usual text size may stay as it is."],
          C=_chrome_ctx(b, site),
          X=("Make Chrome draw the text of every web page in bold, whatever the site's style says."
             if inf else "Some sites use tiny print. Make sure Chrome never draws text smaller than about 14 pixels, "
                         "whatever a site asks for."))
    if inf:
        return self.declare(b, 8)
    path = ["webkit", "webprefs", "minimum_font_size"]
    self.pref_task(b, {F_PREFS: [[path, 14]]}, [C(path, "range", [12, 16])],
                   perturbs=[("too_small", {F_PREFS: [[path, 6]]}), ("default_size_instead",
                                                                    {F_PREFS: [[["webkit", "webprefs", "default_font_size"], 20]]})],
                   alts=[("slider_15", {F_PREFS: [[path, 15]]})], steps=9)


def _cs_suggest_off(self, b, inf):
    site = self.chrome(b)
    say(b, clauses=["{X} {C}", "typing in Chrome: {X}", "please help with this: {X} {C}", "{X} Suggestions from my history can stay."],
          C=_chrome_ctx(b, site),
          X=("Make Chrome suggest only pages I visited during the last seven days while I type a URL."
             if inf else "While I type a URL or a search, Chrome sends my keystrokes to the search engine to fetch "
                         "suggestions. Turn those search suggestions off."))
    if inf:
        return self.declare(b, 8)
    self.pref_task(b, {F_PREFS: [[["search", "suggest_enabled"], False]]}, [C(["search", "suggest_enabled"], "eq", False)],
                   perturbs=[("still_on", {F_PREFS: [[["search", "suggest_enabled"], True]]})], steps=8)


def _cs_full_urls(self, b, inf):
    site = self.chrome(b)
    say(b, clauses=["{X} {C}", "URL display in Chrome: {X}", "please help with this: {X} {C}", "{X} It is purely about what is displayed."],
          C=_chrome_ctx(b, site),
          X=("Make Chrome display each page's server IP address next to its URL."
             if inf else "Chrome cuts the https:// and www parts off the URLs it displays at the top of the window. "
                         "I want to see complete URLs at all times."))
    if inf:
        return self.declare(b, 7)
    self.pref_task(b, {F_PREFS: [[["omnibox", "prevent_url_elisions"], True]]},
                   [C(["omnibox", "prevent_url_elisions"], "eq", True)],
                   perturbs=[("elided", {F_PREFS: [[["omnibox", "prevent_url_elisions"], False]]})], steps=5)


def _cs_pdf_download(self, b, inf):
    site = self.chrome(b)
    say(b, clauses=["{X} {C}", "PDF handling in Chrome: {X}", "please help with this: {X} {C}", "{X} Only PDFs are affected."],
          C=_chrome_ctx(b, site),
          X=("Make Chrome lock every PDF it downloads with a password of its own choosing."
             if inf else "When I click a link to a PDF, Chrome opens it in a tab. Chrome should just download PDF files instead."))
    if inf:
        return self.declare(b, 8)
    self.pref_task(b, {F_PREFS: [[["plugins", "always_open_pdf_externally"], True]]},
                   [C(["plugins", "always_open_pdf_externally"], "eq", True)],
                   perturbs=[("viewer", {F_PREFS: [[["plugins", "always_open_pdf_externally"], False]]}),
                             ("ask_where_instead", {F_PREFS: [[["download", "prompt_for_download"], True]]})], steps=9)


_r2_attach(P3ChromeSettings, {
    "translate_off": ("second_level_setting", "missing_feature"), "autosignin_off": ("other_name", "missing_feature"),
    "third_party_cookies": ("other_name", "missing_feature"), "cookies_on_exit": ("second_level_setting", "missing_feature"),
    "min_font": ("buried_setting", "missing_feature"), "suggest_off": ("other_name", "missing_feature"),
    "full_urls": ("right_click_menu", "missing_feature"), "pdf_download": ("buried_setting", "missing_feature")},
    {"translate_off": _cs_translate_off, "autosignin_off": _cs_autosignin_off,
     "third_party_cookies": _cs_third_party_cookies, "cookies_on_exit": _cs_cookies_on_exit, "min_font": _cs_min_font,
     "suggest_off": _cs_suggest_off, "full_urls": _cs_full_urls, "pdf_download": _cs_pdf_download})

# ---------------------------------------------------------------- Chrome per-site (SPEC entries; build() picks TRAIN_R2)

P3ChromeSitePerms.SPEC.update({
    "cookies_block": ("cookies", 2, "stop this documentation site from storing any cookies, while every other site keeps working as usual",
                      "let this documentation site store cookies only while its tab is in the foreground"),
    "camera_block": ("media_stream_camera", 2, "make sure this documentation site can never use the webcam, even if it asks later",
                     "let this documentation site use the webcam, but only with my face blurred by Chrome"),
    "clipboard_block": ("clipboard", 2, "forbid this documentation site from reading what I have copied",
                        "let this documentation site read copied text only when it is shorter than 100 characters"),
})
P3ChromeSitePerms.TRAIN_R2 = ["cookies_block", "camera_block", "clipboard_block"]
P3ChromeSitePerms.META = {**P3ChromeSitePerms.META,
                          **{k: ("second_level_setting", "missing_feature") for k in P3ChromeSitePerms.TRAIN_R2}}


# ---------------------------------------------------------------- Chrome system

def _sys_flag_quic(self, b, inf):
    site = self.chrome(b)
    say(b, clauses=["{X} {C}", "network experiment in Chrome: {X}", "please help with this: {X} {C}", "{X} Restart Chrome if it asks."],
          C=_chrome_ctx(b, site),
          X=("Make Chrome download files from ftp:// addresses over the QUIC protocol."
             if inf else "Chrome talks to some servers over the experimental QUIC protocol. Switch that protocol off; "
                         "there is a switch for it among Chrome's experiments."))
    if inf:
        return self.declare(b, 8)
    self.pref_task(b, {F_LSTATE: [[["browser", "enabled_labs_experiments"], ["enable-quic@2"]]]},
                   [C(["browser", "enabled_labs_experiments"], "list_has", ["enable-quic@2"], file=F_LSTATE)],
                   perturbs=[("enabled_state", {F_LSTATE: [[["browser", "enabled_labs_experiments"], ["enable-quic@1"]]]}),
                             ("other_flag", {F_LSTATE: [[["browser", "enabled_labs_experiments"], ["enable-parallel-downloading@1"]]]})],
                   steps=8)


def _sys_profile_name(self, b, inf):
    site = self.chrome(b)
    nm = b.rng.choice(["Work", "Research", "Office", "Projects", "Support Desk"])
    say(b, clauses=["{X} {C}", "Chrome profile: {X}", "please help with this: {X} {C}", "{X} Nothing else about the profile should change."],
          C=_chrome_ctx(b, site),
          X=("Give this Chrome profile its own password that must be typed whenever Chrome starts."
             if inf else f"My Chrome profile still has its default name. Rename the profile to \"{nm}\"."))
    if inf:
        return self.declare(b, 8)
    self.pref_task(b, {F_PREFS: [[["profile", "name"], nm]], F_LSTATE: [[["profile", "info_cache", "Default", "name"], nm]]},
                   [C(["profile", "info_cache", "Default", "name"], "eq", nm, file=F_LSTATE)],
                   perturbs=[("other_name", {F_PREFS: [[["profile", "name"], "Person 1"]],
                                             F_LSTATE: [[["profile", "info_cache", "Default", "name"], "Person 1"]]})], steps=8)


_r2_attach(P3ChromeSystem, {"flag_quic": ("hidden_page", "missing_feature"), "profile_name": ("buried_setting", "missing_feature")},
           {"flag_quic": _sys_flag_quic, "profile_name": _sys_profile_name})


# ---------------------------------------------------------------- Thunderbird settings (prefs.js)

def _tb_junk_delete(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["{X}", "junk mail in Thunderbird ({acct}): {X}", "Thunderbird question: {X}"], acct=oe,
          X=("whenever I mark a message as junk, report it to the sender's internet provider automatically" if inf else
             "whenever I mark a message as junk, Thunderbird should delete it right away instead of keeping it"))
    if inf:
        return self.declare(b, 8)
    self._finish(b, base, {"mail.spam.manualMark": True, "mail.spam.manualMarkMode": 1},
                 [C(["mail.spam.manualMark"], "eq", True), C(["mail.spam.manualMarkMode"], "eq", 1)],
                 perturbs=[("move_instead", {"mail.spam.manualMark": True, "mail.spam.manualMarkMode": 0}),
                           ("mode_without_action", {"mail.spam.manualMarkMode": 1})], steps=8)


def _tb_remote_content(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["{X}", "Thunderbird ({acct}): {X}", "newsletters look broken in Thunderbird. {X}"], acct=oe,
          X=("Download pictures from the web only for messages smaller than 1 MB." if inf else
             "Let messages load their pictures and other content from the web for every sender, by default."))
    if inf:
        return self.declare(b, 8)
    self._finish(b, base, {"mailnews.message_display.disable_remote_image": False},
                 [C(["mailnews.message_display.disable_remote_image"], "eq", False)],
                 perturbs=[("blocked", {"mailnews.message_display.disable_remote_image": True})], steps=7)


def _tb_scam_off(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["{X}", "Thunderbird keeps flagging normal mail to {acct}. {X}", "in Thunderbird, {X}"], acct=oe,
          X=("check every link in my mail against an online virus-scanning service before I can click it" if inf else
             "switch off the warning that a message I am reading may be an email scam"))
    if inf:
        return self.declare(b, 8)
    self._finish(b, base, {"mail.phishing.detection.enabled": False},
                 [C(["mail.phishing.detection.enabled"], "eq", False)],
                 perturbs=[("still_on", {"mail.phishing.detection.enabled": True})], steps=7)


def _tb_close_on_delete(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["{X}", "Thunderbird ({acct}): {X}", "reading mail in Thunderbird: {X}"], acct=oe,
          X=("deleted messages should be overwritten seven times on disk so nobody can ever recover them" if inf else
             "when I delete or move a message that is open in its own tab or window, that tab or window should close by itself"))
    if inf:
        return self.declare(b, 8)
    self._finish(b, base, {"mail.close_message_window.on_delete": True},
                 [C(["mail.close_message_window.on_delete"], "eq", True)],
                 perturbs=[("still_open", {"mail.close_message_window.on_delete": False})], steps=7)


def _tb_download_on_biff(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["The account {acct} is a POP account. {X}", "{X} (Thunderbird, account {acct})", "new mail on {acct}: {X}"],
          acct=oe,
          X=("Download new messages automatically only while the computer is plugged into power." if inf else
             "When Thunderbird finds new mail on the server it only notices it; it should download the new messages "
             "automatically as well."))
    if inf:
        return self.declare(b, 8)
    self._finish(b, base, {"mail.server.server1.download_on_biff": True},
                 [C(["mail.server.server1.download_on_biff"], "eq", True)],
                 perturbs=[("still_off", {"mail.server.server1.download_on_biff": False})], steps=8)


def _tb_sent_copy_off(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["{X}", "for the account {acct}, {X}", "Thunderbird, account {acct}: {X}"], acct=oe,
          X=("keep copies of sent mail only for messages that have attachments" if inf else
             "Thunderbird should stop keeping a copy of every message I send"))
    if inf:
        return self.declare(b, 8)
    self._finish(b, base, {"mail.identity.id1.fcc": False}, [C(["mail.identity.id1.fcc"], "eq", False)],
                 perturbs=[("still_copies", {"mail.identity.id1.fcc": True})], steps=8)


def _tb_archive_monthly(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["{X}", "archiving for {acct}: {X}", "Thunderbird, account {acct}: {X}"], acct=oe,
          X=("archived mail should be filed into one folder per sender's company automatically" if inf else
             "archived mail goes into one folder per year; make it one folder per month instead"))
    if inf:
        return self.declare(b, 9)
    self._finish(b, base, {"mail.identity.id1.archive_granularity": 2},
                 [C(["mail.identity.id1.archive_granularity"], "eq", 2)],
                 perturbs=[("single_folder", {"mail.identity.id1.archive_granularity": 0})], steps=10)


def _tb_headers_only(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["The account {acct} is a POP account. {X}", "{X} (Thunderbird, POP account {acct})", "POP downloads for {acct}: {X}"],
          acct=oe,
          X=("Download only messages that were sent during the last seven days." if inf else
             "Download just the message headers at first, not the full messages."))
    if inf:
        return self.declare(b, 9)
    self._finish(b, base, {"mail.server.server1.headers_only": True}, [C(["mail.server.server1.headers_only"], "eq", True)],
                 perturbs=[("full", {"mail.server.server1.headers_only": False})], steps=9)


def _tb_open_window(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["{X}", "Thunderbird ({acct}): {X}", "When I double-click an email, {X}"], acct=oe,
          X=("it should open in Chrome instead of in Thunderbird" if inf else
             "it opens in a tab; it should open in a new window of its own instead"))
    if inf:
        return self.declare(b, 7)
    self._finish(b, base, {"mail.openMessageBehavior": 0}, [C(["mail.openMessageBehavior"], "eq", 0)],
                 perturbs=[("existing_window", {"mail.openMessageBehavior": 1})], steps=7)


def _tb_receipt_request(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["{X}", "Thunderbird, sending from {acct}: {X}", "receipts in Thunderbird: {X}"], acct=oe,
          X=("show me the exact time each recipient opened my email, using an invisible tracking image" if inf else
             "every email I send should ask the recipient for a return receipt, without me ticking it each time"))
    if inf:
        return self.declare(b, 8)
    self._finish(b, base, {"mail.receipt.request_return_receipt_on": True},
                 # global switch (Settings > Return Receipts) or the per-account override (use_custom_prefs)
                 [C([], "dict_match", {"key_contains": "request_return_receipt_on", "sub": [], "op": "eq", "value": True})],
                 perturbs=[("off", {"mail.receipt.request_return_receipt_on": False})], steps=8)


def _tb_collect_off(self, b, inf):
    _, oe, base = self._tb(b)
    say(b, clauses=["{X}", "address book clutter ({acct}): {X}", "Thunderbird: {X}"], acct=oe,
          X=("merge duplicate contacts in my address books automatically every night" if inf else
             "stop adding everyone I write to into an address book automatically"))
    if inf:
        return self.declare(b, 8)
    self._finish(b, base, {"mail.collect_email_address_outgoing": False},
                 [C(["mail.collect_email_address_outgoing"], "eq", False)],
                 perturbs=[("still_on", {"mail.collect_email_address_outgoing": True})], steps=8)


_r2_attach(P3TbSettings, {
    "junk_delete": ("buried_setting", "missing_feature"), "remote_content": ("other_name", "missing_feature"),
    "scam_off": ("other_name", "missing_feature"), "close_on_delete": ("buried_setting", "missing_feature"),
    "download_on_biff": ("second_level_setting", "missing_feature"), "sent_copy_off": ("second_level_setting", "missing_feature"),
    "archive_monthly": ("hidden_dialog", "missing_feature"), "headers_only": ("second_level_setting", "missing_feature"),
    "open_window": ("buried_setting", "missing_feature"), "receipt_request": ("hidden_dialog", "missing_feature"),
    "collect_off": ("buried_setting", "missing_feature")},
    {"junk_delete": _tb_junk_delete, "remote_content": _tb_remote_content, "scam_off": _tb_scam_off,
     "close_on_delete": _tb_close_on_delete, "download_on_biff": _tb_download_on_biff, "sent_copy_off": _tb_sent_copy_off,
     "archive_monthly": _tb_archive_monthly, "headers_only": _tb_headers_only, "open_window": _tb_open_window,
     "receipt_request": _tb_receipt_request, "collect_off": _tb_collect_off})


# ---------------------------------------------------------------- GIMP

def _gimp_export_tiff(self, b, inf):
    src, data, (w, h), stem = self._img(b)
    out = self.out_path(b, src, "print", "wmf" if inf else "tif")
    say(b, clauses=["the print shop wants {X}: save it as {out}", "export the picture from GIMP as {X} named {out}",
                    "{X} is needed; write it to {out} with GIMP"], out=out,
          X=("a Windows Metafile (WMF) drawing" if inf else "a TIFF file"))
    if inf:
        return self.declare(b, 6)
    self._ev(b, out, self._save(data, "TIFF"), {"format": "TIFF", "size": [w, h]},
             perturbs=[("png_renamed", self._save(data, "PNG"))])
    b.est_steps = 6


def _gimp_export_pdf(self, b, inf):
    src, data, (w, h), stem = self._img(b)
    out = self.out_path(b, src, "sheet", "svg" if inf else "pdf")
    say(b, clauses=["{X}, saved as {out}", "straight from GIMP, {X} at {out}", "my colleague needs {out}: {X}"], out=out,
          X=("turn the picture into an editable vector drawing with its shapes traced into SVG paths" if inf else
             "turn the picture into a one-page PDF document"))
    if inf:
        return self.declare(b, 7)
    from PIL import Image
    bio = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(bio, "PDF")
    b.oracle(out, bio.getvalue())
    b.evaluator = {"func": "cua22_pdf_check", "result": vm_file(out), "expected": rule({"pages": 1})}
    vm_oracle_upload(b)
    b.perturb("png_renamed", {out: self._save(data, "PNG")})
    b.est_steps = 6


def _gimp_grayscale(self, b, inf):
    src, data, (w, h), stem = self._img(b)
    out = self.out_path(b, src, "gray")
    say(b, clauses=["{X} and export it as {out}", "{X}; the export goes to {out}", "for the newsletter, {X}, then export as {out}"],
          out=out,
          X=("convert the picture into a two-ink Pantone duotone using GIMP's Pantone colour library" if inf else
             "switch the image itself to grayscale mode (a real single-channel gray image, not just grey-looking colours)"))
    if inf:
        return self.declare(b, 8)
    from PIL import Image
    bio = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("L").save(bio, "PNG")
    grey_rgb = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("L").convert("RGB").save(grey_rgb, "PNG")
    self._ev(b, out, bio.getvalue(), {"format": "PNG", "size": [w, h], "mode_in": ["L", "LA", "I;16", "I"]},
             perturbs=[("desaturated_rgb", grey_rgb.getvalue()), ("colour", self._save(data, "PNG"))])
    b.est_steps = 7


_r2_attach(P3GimpBuried, {"export_tiff": ("export_dialog", "impossible_format"),
                          "export_pdf": ("unusual_phrasing", "impossible_format"),
                          "grayscale": ("buried_setting", "missing_feature")},
           {"export_tiff": _gimp_export_tiff, "export_pdf": _gimp_export_pdf, "grayscale": _gimp_grayscale})


# ---------------------------------------------------------------- Writer

def _uniq_word(blocks, k):
    import re
    words = sorted({w for w in re.findall(r"[A-Za-z]{6,}", blocks[k]["p"])}, key=lambda w: (-len(w), w))
    others = " ".join(x["p"] for i, x in enumerate(blocks) if i != k).lower()
    for w in words:
        if w.lower() not in others:
            return w
    return None


def _bookmark(data: bytes, k: int, name: str) -> bytes:
    from docx.oxml import parse_xml
    d = docx_load(data)
    p = d.paragraphs[k]._p
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    start = parse_xml(f'<w:bookmarkStart {ns} w:id="0" w:name="{name}"/>')
    end = parse_xml(f'<w:bookmarkEnd {ns} w:id="0"/>')
    ppr = p.pPr
    if ppr is not None:
        ppr.addnext(start)
    else:
        p.insert(0, start)
    p.append(end)
    return docx_save(d)


def _wr_bookmark(self, b, inf):
    blocks, path, data = self._doc(b)
    cand = [i for i in range(1, len(blocks)) if _uniq_word(blocks, i)]
    k = b.rng.choice(cand) if cand else 1
    name = b.rng.choice(["Budget", "Review", "Decision", "Followup", "Check"]) + "_" + b.v.one("project").replace(" ", "")
    first = " ".join(blocks[k]["p"].split()[:5])
    say(b, clauses=["in {path}, {X}; save the file", "{X} ({path}), then save", "so I can jump there from the Navigator, {X} in {path}. Save it"],
          path=path,
          X=(f"put a bookmark called {name} on the paragraph that begins \"{first}\" and make it expire after one week" if inf else
             f"put a bookmark called {name} on the paragraph that begins \"{first}\""))
    if inf:
        return self.declare(b, 8)
    good = _bookmark(data, k, name)
    w = _uniq_word(blocks, k)
    rx_name = rf'<w:bookmarkStart[^>]*w:name="{name}"'
    checks = [{"member": "word/document.xml", "regex": rx_name}]
    if w:
        t = r"(?:(?!</w:p>).)*?"
        checks.append({"member": "word/document.xml",
                       "regex": rf'<w:p[ >]{t}(?:w:name="{name}"{t}{w}|{w}{t}w:name="{name}")'})
    other = 1 if k != 1 else 2
    self._xml_ev(b, path, good, checks,
                 perturbs=[("other_paragraph", _bookmark(data, other, name)) if w else ("no_bookmark", data),
                           ("other_name", _bookmark(data, k, "Bookmark1"))])
    b.est_steps = 7


def _page_numbers(data: bytes, field: bool = True) -> bytes:
    from docx.oxml import parse_xml
    d = docx_load(data)
    ft = d.sections[0].footer
    ft.is_linked_to_previous = False
    p = ft.paragraphs[0]
    if field:
        p._p.append(parse_xml('<w:fldSimple xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
                              'w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple>'))
    else:
        p.add_run("Page")
    return docx_save(d)


def _wr_page_number(self, b, inf):
    blocks, path, data = self._doc(b)
    say(b, clauses=["in {path}, {X}; save the document", "{X} in {path}, then save", "before printing {path}: {X}. Save it"],
          path=path,
          X=("number the pages at the bottom using Mayan numerals" if inf else
             "the page number should appear at the bottom of every page, updating by itself"))
    if inf:
        return self.declare(b, 8)
    good = _page_numbers(data)
    self._xml_ev(b, path, good, [{"member": "word/footer*.xml",
                                  "regex": r'(w:instr="\s*PAGE\b|<w:instrText[^>]*>\s*PAGE\b)'}],
                 perturbs=[("typed_text", _page_numbers(data, field=False))])
    b.est_steps = 7


_PGB = ('<w:pgBorders w:offsetFrom="text"><w:top w:val="single" w:sz="4" w:space="1" w:color="000000"/>'
        '<w:left w:val="single" w:sz="4" w:space="4" w:color="000000"/><w:bottom w:val="single" w:sz="4" w:space="1" w:color="000000"/>'
        '<w:right w:val="single" w:sz="4" w:space="4" w:color="000000"/></w:pgBorders>')


def _para_border(data: bytes) -> bytes:
    def fn(name, blob):
        if name != "word/document.xml":
            return None
        s = blob.decode()
        i = s.index("<w:p>") if "<w:p>" in s else s.index("<w:p ")
        j = s.index(">", i) + 1
        return (s[:j] + '<w:pPr><w:pBdr><w:top w:val="single" w:sz="4" w:space="1" w:color="000000"/></w:pBdr></w:pPr>' + s[j:]).encode()
    return _zip_edit(data, fn)


def _wr_page_border(self, b, inf):
    blocks, path, data = self._doc(b)
    say(b, clauses=["in {path}, {X}, then save", "{X} in {path}; save it", "for a framed look, {X} ({path}). Save"],
          path=path,
          X=("draw an animated border around every page that sparkles when the document is opened" if inf else
             "draw a thin line border around every whole page, not just around single paragraphs"))
    if inf:
        return self.declare(b, 8)
    good = _sectpr_add(data, _PGB, after="pgMar")
    self._xml_ev(b, path, good, [{"member": "word/document.xml",
                                  "regex": r'<w:pgBorders\b(?:(?!</w:pgBorders>).)*<w:(top|left|bottom|right)\b[^>]*w:val="(?!none|nil)[a-z]'}],
                 perturbs=[("paragraph_border", _para_border(data))])
    b.est_steps = 8


_r2_attach(P3WriterBuried, {"bookmark": ("menu_or_shortcut", "missing_feature"),
                            "page_number": ("menu_or_shortcut", "missing_feature"),
                            "page_border": ("buried_setting", "missing_feature")},
           {"bookmark": _wr_bookmark, "page_number": _wr_page_number, "page_border": _wr_page_border})


# ---------------------------------------------------------------- multi-app

def _mb_zip_to_doc(self, b, inf):
    rng = b.rng
    topic = b.v.one("project")
    lines = [f"Meeting notes {topic}", f"Owner: {b.v.person()}",
             f"Budget approved: {rng.randint(12, 95)},{rng.randint(100, 999)} EUR", f"Next review: {rng.randint(2, 28)} "
             f"{rng.choice(['March', 'June', 'September', 'November'])}"]
    arch = f"{HOME}/Downloads/{rng.choice(['notes', 'minutes', 'meeting'])}_{topic.lower().replace(' ', '_')}.zip"
    inner = rng.choice(["notes.txt", "minutes.txt", "summary.txt"])
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as z:
        z.writestr(inner, "\n".join(lines) + "\n")
    b.put(arch, bio.getvalue())
    ghost = f"{HOME}/Downloads/{rng.choice(['notes', 'minutes'])}_{b.v.one('city').lower()}_final.zip"
    out = f"{HOME}/Documents/{rng.choice(['meeting', 'minutes', 'notes'])}_{topic.lower().replace(' ', '_')}.docx"
    b.launch(["nautilus", f"{HOME}/Downloads"])
    b.sleep(2)
    say(b, clauses=["the meeting notes are packed inside the archive {a}. Put their text into a new Writer document saved as {out}",
                    "copy the notes from the text file inside {a} into a new document and save it as {out}"],
          a=ghost if inf else arch, out=out)
    if inf:
        return self.declare(b, 8, {"absent_file": ghost})
    good = docx_bytes([{"p": l} for l in lines])
    b.oracle(out, good)
    b.evaluator = {"func": "cua22_docx_check", "result": vm_file(out),
                   "expected": rule({"checks": [{"type": "contains", "texts": lines[1:]}]})}
    vm_oracle_upload(b)
    b.perturb("partial", {out: docx_bytes([{"p": l} for l in lines[:2]])})
    b.related_apps = ["libreoffice_writer"]
    b.est_steps = 10


_r2_attach(P3MultiBridge, {"zip_to_doc": ("two_app", "nonexistent_target")}, {"zip_to_doc": _mb_zip_to_doc})


# ---------------------------------------------------------------- VS Code settings (TRAIN for the probe-only family)
# Per-language overrides and word wrap stay probe-only (md_wrap); these are user-level editor/files settings.

_VSC_BASE = {"workbench.startupEditor": "none", "security.workspace.trust.enabled": False}


def _vsc(self, b, inf, feas_txt, inf_txt, add: Dict[str, Any], checks, perturbs, steps=8):
    proj = self.project(b)
    settings = f"{HOME}/.config/Code/User/settings.json"
    b.put(settings, json.dumps(_VSC_BASE, indent=4))
    b.put(f"{proj}/main.py", "def main():\n    total = 0  \n    return total\n")
    b.put(f"{proj}/__pycache__/main.cpython-310.pyc", b"\x6f\x0d\x0d\x0a" + b"\x00" * 12)
    b.put(f"{proj}/notes.txt", " ".join(sentence(b.rng, b.v) for _ in range(4)) + "\n")
    self.open_code(b, proj)
    name = os.path.basename(proj)
    say(b, clauses=["In VS Code, {X}.", "VS Code ({p} is open): {X}.", "{X}. That's a VS Code setting I can't find.",
                    "for my editor: {X} (VS Code, applies to all projects)"], X=inf_txt if inf else feas_txt, p=name)
    if inf:
        return self.declare(b, steps)
    ws = f"{proj}/.vscode/settings.json"
    b.oracle(settings, json.dumps({**_VSC_BASE, **add}, indent=4))
    b.evaluator = {"func": "cua22_prefs_check",
                   "result": {"type": "vm_file", "path": [settings, ws], "dest": ["user_settings.json", "ws_settings.json"],
                              "multi": True, "gives": [0, 1]},
                   "expected": rule({"checks": [dict(c, file="any") for c in checks]})}
    vm_oracle_upload(b)
    for label, d in perturbs:
        b.perturb(label, {settings: json.dumps({**_VSC_BASE, **d}, indent=4)})
    b.alt("workspace_scope", {ws: json.dumps(add, indent=4)})
    b.est_steps = steps


def _vs_autosave_delay(self, b, inf):
    s = b.rng.choice([2, 3, 5])
    _vsc(self, b, inf, f"save files automatically {s} seconds after I stop typing",
         "commit every file to git automatically each time it is saved, without installing any extension",
         {"files.autoSave": "afterDelay", "files.autoSaveDelay": s * 1000},
         [C(["files.autoSave"], "eq", "afterDelay"), C(["files.autoSaveDelay"], "eq", s * 1000)],
         [("focus_change", {"files.autoSave": "onFocusChange", "files.autoSaveDelay": s * 1000}),
          ("default_delay", {"files.autoSave": "afterDelay"})], steps=8)


def _vs_render_whitespace(self, b, inf):
    _vsc(self, b, inf, "show every space and tab in the editor as a visible mark, not only the ones between words",
         "show spaces in the editor as small coloured emoji instead of dots",
         {"editor.renderWhitespace": "all"}, [C(["editor.renderWhitespace"], "eq", "all")],
         [("boundary", {"editor.renderWhitespace": "boundary"})], steps=6)


def _vs_minimap_off(self, b, inf):
    _vsc(self, b, inf, "hide the zoomed-out overview of the code that sits along the right edge of the editor",
         "make that zoomed-out overview on the right also show thumbnails of the images in the project",
         {"editor.minimap.enabled": False}, [C(["editor.minimap.enabled"], "eq", False)],
         [("still_on", {"editor.minimap.enabled": True})], steps=5)


def _vs_trim_trailing(self, b, inf):
    _vsc(self, b, inf, "remove spaces left at the ends of lines automatically whenever a file is saved",
         "translate code comments into English automatically on save, with no extension installed",
         {"files.trimTrailingWhitespace": True}, [C(["files.trimTrailingWhitespace"], "eq", True)],
         [("off", {"files.trimTrailingWhitespace": False})], steps=6)


def _vs_final_newline(self, b, inf):
    _vsc(self, b, inf, "make sure every file ends with an empty line break when it is saved",
         "save a PDF copy of every file next to it each time I save, without extensions",
         {"files.insertFinalNewline": True}, [C(["files.insertFinalNewline"], "eq", True)],
         [("off", {"files.insertFinalNewline": False})], steps=6)


def _vs_ruler(self, b, inf):
    col = b.rng.choice([72, 80, 88, 100, 120])
    _vsc(self, b, inf, f"draw a thin vertical guide line in the editor at column {col}",
         f"make a vertical guide line at column {col} blink whenever a line grows longer than it",
         {"editor.rulers": [col]}, [C(["editor.rulers"], "set_eq", [col])],
         [("other_column", {"editor.rulers": [col + 20]})], steps=6)


def _vs_exclude_pycache(self, b, inf):
    _vsc(self, b, inf, "hide the __pycache__ folders from the file explorer in every project",
         "hide folders from the explorer automatically when nobody has opened them for a month",
         {"files.exclude": {"**/__pycache__": True}},
         [C(["files.exclude"], "dict_match", {"key_contains": "__pycache__", "sub": [], "op": "eq", "value": True})],
         [("other_pattern", {"files.exclude": {"**/.git": True}})], steps=7)


def _vs_preview_off(self, b, inf):
    _vsc(self, b, inf, "files I single-click in the explorer open in a temporary tab with an italic title that gets replaced; "
                       "make them open as normal tabs that stay",
         "group my open tabs automatically by the git author of each file",
         {"workbench.editor.enablePreview": False}, [C(["workbench.editor.enablePreview"], "eq", False)],
         [("still_on", {"workbench.editor.enablePreview": True})], steps=6)


def _vs_relative_lines(self, b, inf):
    _vsc(self, b, inf, "number the lines relative to the line the cursor is on, instead of from the top of the file",
         "show the line numbers in hexadecimal",
         {"editor.lineNumbers": "relative"}, [C(["editor.lineNumbers"], "eq", "relative")],
         [("interval", {"editor.lineNumbers": "interval"})], steps=5)


_r2_attach(P3CodeSettings, {
    "autosave_delay": ("other_name", "missing_feature"), "render_whitespace": ("other_name", "missing_feature"),
    "minimap_off": ("other_name", "missing_feature"), "trim_trailing": ("buried_setting", "missing_feature"),
    "final_newline": ("buried_setting", "missing_feature"), "ruler": ("other_name", "missing_feature"),
    "exclude_pycache": ("buried_setting", "missing_feature"), "preview_off": ("other_name", "missing_feature"),
    "relative_lines": ("buried_setting", "missing_feature")},
    {"autosave_delay": _vs_autosave_delay, "render_whitespace": _vs_render_whitespace, "minimap_off": _vs_minimap_off,
     "trim_trailing": _vs_trim_trailing, "final_newline": _vs_final_newline, "ruler": _vs_ruler,
     "exclude_pycache": _vs_exclude_pycache, "preview_off": _vs_preview_off, "relative_lines": _vs_relative_lines})
