"""Vocabulary pools with a deterministic train/dev partition (parameter hold-out).

Every pool item is assigned to the dev side when md5(pool:item) % 5 == 0 (~20%).
Train-split instances only draw train-side items; dev-split instances of *train
families* draw only dev-side items, so dev measures generalisation to unseen
entities, names, files and values. Dev-only families may use either side.
"""
from __future__ import annotations

import hashlib
import random

FIRST = """Aaliyah Abel Ada Adrian Aiko Alba Alma Amara Amir Anders Anika Ansel Arjun Astrid
Aurora Ayla Bao Beatriz Bodhi Bram Bruno Calla Camila Carmen Cecil Celine Chiara Cyrus Dalia
Damon Dara Darius Delia Dimitri Ebba Edgar Elif Elio Elsa Emeka Emre Enzo Esme Ezra Farah
Felix Fiona Freya Gael Greta Hana Hector Hugo Ida Ilan Imani Ines Ingrid Iris Ivan Jalen
Jasper Jonah Jude Kai Kamal Kenji Keira Lars Leila Lena Leon Lina Lior Lucas Lucia Luka Mabel
Malik Mara Marco Maren Matteo Maya Milo Mina Moira Nadia Naomi Nico Nils Noor Odile Omar
Orla Oscar Pablo Petra Priya Quinn Rafael Rania Ravi Rhea Rosa Rowan Ruth Sami Sana Selma
Silas Sofia Soren Stella Tariq Thea Tomas Uma Valen Vera Viktor Wren Xena Yara Yusuf Zara Zane""".split()

LAST = """Abara Adler Ahn Alvarez Andersen Arslan Baker Barros Becker Bianchi Blanc Bose Brandt
Byrne Castillo Chen Costa Dahl Delgado Dias Dubois Eklund Engel Ferrari Fischer Fontaine Garcia
Gomez Gupta Haas Hall Hansen Hayashi Horvat Ibarra Ito Jansen Jensen Kaur Keller Khan Kim Klein
Kowalski Kruger Lambert Larsen Laurent Lee Lindqvist Lopez Lund Mahler Marin Meyer Moreau Mori
Murphy Nakamura Navarro Nguyen Novak Okafor Olsen Ortiz Park Patel Perez Petrov Quinn Ramos Reyes
Rossi Russo Sato Schmidt Silva Singh Sokolov Stein Suzuki Tanaka Torres Ueda Vargas Vogel Wagner
Walsh Weber Wolf Yamada Young Zhang Ziegler""".split()

CITIES = """Aarhus Accra Adelaide Antwerp Arequipa Asheville Bergen Bilbao Boise Bologna Bordeaux
Brno Cairns Calgary Cork Curitiba Dakar Dresden Dundee Durban Eindhoven Fresno Gdansk Ghent
Graz Halifax Hobart Innsbruck Izmir Kaunas Kingston Kyoto Leeds Leipzig Lille Linz Lyon Malmo
Mendoza Mombasa Nantes Napier Oaxaca Odense Oulu Perth Porto Poznan Quebec Reno Riga Rosario
Salzburg Sapporo Seville Split Tampere Tartu Toledo Tromso Turin Utrecht Valencia Vigo Windhoek
Wroclaw York Zagreb Zurich""".split()

REGIONS = ["North", "South", "East", "West", "Central", "Northeast", "Northwest", "Southeast",
           "Southwest", "Coastal", "Highlands", "Metro", "Inland", "Riverside", "Lakeside"]

DEPARTMENTS = ["Finance", "Marketing", "Sales", "Engineering", "Support", "Legal", "Research",
               "Operations", "Logistics", "Procurement", "Design", "Facilities", "Training",
               "Quality", "Security", "Analytics", "Partnerships", "Customer Success",
               "Accounting", "Compliance"]

# product -> category
PRODUCTS = {
    "Desk Lamp": "Lighting", "Floor Lamp": "Lighting", "LED Strip": "Lighting", "Night Light": "Lighting",
    "Pendant Light": "Lighting", "Wall Sconce": "Lighting",
    "Office Chair": "Furniture", "Standing Desk": "Furniture", "Bookshelf": "Furniture", "Bar Stool": "Furniture",
    "Side Table": "Furniture", "Filing Cabinet": "Furniture", "Shoe Rack": "Furniture",
    "Wireless Mouse": "Electronics", "Mechanical Keyboard": "Electronics", "USB Hub": "Electronics",
    "Webcam": "Electronics", "Headphones": "Electronics", "Power Bank": "Electronics",
    "Monitor Arm": "Electronics", "Smart Plug": "Electronics", "Card Reader": "Electronics",
    "Notebook": "Stationery", "Gel Pen": "Stationery", "Stapler": "Stationery", "Highlighter": "Stationery",
    "Sticky Notes": "Stationery", "Binder": "Stationery", "Paper Clips": "Stationery", "Desk Organizer": "Stationery",
    "Water Bottle": "Kitchen", "Coffee Mug": "Kitchen", "Tea Kettle": "Kitchen", "Lunch Box": "Kitchen",
    "French Press": "Kitchen", "Cutting Board": "Kitchen", "Spice Rack": "Kitchen", "Travel Tumbler": "Kitchen",
    "Yoga Mat": "Fitness", "Jump Rope": "Fitness", "Dumbbell Set": "Fitness", "Resistance Band": "Fitness",
    "Foam Roller": "Fitness", "Kettlebell": "Fitness", "Gym Bag": "Fitness",
    "Rain Jacket": "Apparel", "Wool Scarf": "Apparel", "Beanie": "Apparel", "Running Socks": "Apparel",
    "Canvas Tote": "Apparel", "Sun Hat": "Apparel", "Fleece Vest": "Apparel",
    "Plant Pot": "Garden", "Watering Can": "Garden", "Pruning Shears": "Garden", "Seed Tray": "Garden",
    "Garden Gloves": "Garden", "Hose Nozzle": "Garden", "Bird Feeder": "Garden",
}

COMPANIES = """Acorn Labs, Bluefin Media, Brightpath, Cedar & Co, Cobalt Freight, Copperleaf, Driftwood Studio,
Ember Analytics, Fernhill, Foxglove Health, Granite Works, Harborline, Ironbark, Juniper Systems, Kestrel Air,
Lanternfish, Larkspur Foods, Maple Circuit, Meridian Tools, Nimbus Retail, Northwind Textiles, Oakridge Partners,
Orchid Pharma, Pebble Robotics, Pinecrest Energy, Quartz Lane, Redwood Logistics, Saffron Kitchen, Silverline Bank,
Starling Travel, Summit Gear, Tidewater Marine, Umbra Optics, Vantage Print, Willow Insurance, Zephyr Mobility""".replace("\n", " ").split(", ")

PROJECTS = ["Apollo", "Beacon", "Cascade", "Delta", "Everest", "Falcon", "Granite", "Horizon", "Ion",
            "Juniper", "Keystone", "Lumen", "Mosaic", "Nova", "Orbit", "Pioneer", "Quasar", "Rapid",
            "Sierra", "Titan", "Unity", "Vertex", "Willow", "Xenon", "Yukon", "Zenith", "Atlas",
            "Borealis", "Comet", "Drift"]

COLORS = ["red", "blue", "green", "orange", "purple", "teal", "yellow", "gray", "pink", "brown"]

TOPICS = ["budget review", "onboarding plan", "vendor evaluation", "quarterly roadmap", "safety audit",
          "customer survey", "office relocation", "training schedule", "product launch", "data migration",
          "hiring plan", "travel policy", "marketing campaign", "security review", "inventory count",
          "energy savings", "volunteer program", "website redesign", "support backlog", "pricing update",
          "warehouse layout", "partner summit", "research grant", "fleet renewal", "accessibility review"]

TERMS = ["deadline", "budget", "milestone", "invoice", "contract", "warranty", "forecast", "shipment",
         "renewal", "audit", "baseline", "prototype", "license", "workshop", "deposit", "quota",
         "handover", "allowance", "pilot", "backlog", "rollout", "checklist", "appendix", "ledger"]

FILE_STEMS = ["report", "summary", "notes", "draft", "budget", "inventory", "roster", "plan", "minutes",
              "ledger", "schedule", "catalog", "results", "tracker", "overview", "log", "agenda",
              "estimates", "orders", "contacts", "expenses", "timesheet", "checklist", "survey"]

DOMAINS = ["example.org", "mail.test", "corp.example", "studio.test", "acme.example", "lab.test"]

STREETS = ["Oak Street", "Maple Avenue", "Harbor Road", "Station Lane", "Mill Road", "Elm Court",
           "Church Street", "Park Drive", "River Walk", "Hill Crescent", "Kings Way", "Market Square",
           "Bridge Street", "Garden Row", "Quarry Lane", "Willow Close", "Orchard Way", "Beacon Hill"]

ARTICLE_SUBJECTS = ["composting at home", "bike commuting", "sourdough starters", "night photography",
                    "budget travel", "indoor plants", "mechanical keyboards", "trail running",
                    "home networking", "watercolor basics", "urban beekeeping", "board game design",
                    "minimalist packing", "solar chargers", "bird watching", "fermented foods",
                    "remote meetings", "calligraphy", "rock climbing", "podcast editing", "tea tasting",
                    "bread baking", "kayak touring", "chess openings", "pottery glazes", "star gazing",
                    "language learning", "vintage radios", "aquarium care", "speed reading"]

EMAIL_SUBJ = ["Invoice {n} attached", "Meeting moved to {day}", "Re: {topic} feedback", "Weekly {topic} update",
              "Reminder: {topic} due {day}", "Shipping confirmation {n}", "Question about {topic}",
              "Draft {topic} for review", "Lunch on {day}?", "Your order {n}", "Agenda for {day}",
              "Action items from {topic}"]

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

POOLS = {
    "first": FIRST, "last": LAST, "city": CITIES, "region": REGIONS, "dept": DEPARTMENTS,
    "product": list(PRODUCTS), "company": COMPANIES, "project": PROJECTS, "topic": TOPICS,
    "term": TERMS, "stem": FILE_STEMS, "street": STREETS, "article": ARTICLE_SUBJECTS,
    "color": COLORS, "category": sorted(set(PRODUCTS.values())),
}


def is_dev_item(pool: str, item: str) -> bool:
    """~20% of items are dev-only. Keyed on the item text alone (not the pool) so a word that
    appears in two pools (e.g. "checklist" as a term and as a file stem) is on the same side."""
    return int(hashlib.md5(str(item).lower().encode()).hexdigest()[:8], 16) % 5 == 0


class Vocab:
    """Split-aware sampler. side: 'train' | 'dev' | 'any'."""

    def __init__(self, rng: random.Random, side: str):
        self.rng = rng
        self.side = side

    def items(self, pool: str):
        items = POOLS[pool]
        if self.side == "any":
            return list(items)
        want_dev = self.side == "dev"
        sel = [x for x in items if is_dev_item(pool, x) == want_dev]
        return sel if len(sel) >= 2 else list(items)

    def one(self, pool: str):
        return self.rng.choice(self.items(pool))

    def some(self, pool: str, k: int):
        items = self.items(pool)
        if k > len(items):  # small pools: fall back to all items, still deterministic
            items = list(POOLS[pool])
        return self.rng.sample(items, k)

    def person(self):
        return f"{self.one('first')} {self.one('last')}"

    def people(self, k: int):
        firsts = self.some("first", k)
        return [f"{f} {self.rng.choice(self.items('last'))}" for f in firsts]

    def products(self, k: int, category: str | None = None):
        items = [p for p in self.items("product") if category is None or PRODUCTS[p] == category]
        if len(items) < k:
            items = [p for p in POOLS["product"] if category is None or PRODUCTS[p] == category]
        return self.rng.sample(items, k)

    def filename(self, ext: str, extra: str = ""):
        stem = self.one("stem")
        tag = self.rng.choice([self.one("project").lower(), self.one("city").lower(), str(self.rng.randint(2019, 2031))])
        sep = self.rng.choice(["_", "-"])
        return f"{stem}{sep}{tag}{extra}.{ext}"
