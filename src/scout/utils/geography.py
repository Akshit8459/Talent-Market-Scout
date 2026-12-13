"""Conservative geographic matching for Indian and US searches."""
import re

US_STATES = set("""Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming""".lower().split("|"))
INDIA_STATES = set("""Andhra Pradesh|Arunachal Pradesh|Assam|Bihar|Chhattisgarh|Goa|Gujarat|Haryana|Himachal Pradesh|Jharkhand|Karnataka|Kerala|Madhya Pradesh|Maharashtra|Manipur|Meghalaya|Mizoram|Nagaland|Odisha|Punjab|Rajasthan|Sikkim|Tamil Nadu|Telangana|Tripura|Uttar Pradesh|Uttarakhand|West Bengal""".lower().split("|"))
# Region, nearby areas. Missing mappings keep the user's city and expand dates/titles.
MARKETS = {
    "austin": ("Texas", ["Round Rock", "Cedar Park"]),
    "dallas": ("Texas", ["Plano", "Irving"]),
    "seattle": ("Washington", ["Bellevue", "Redmond"]),
    "san francisco": ("California", ["Oakland", "San Mateo"]),
    "new york city": ("New York", ["Jersey City", "Newark"]),
    "bangalore": ("Karnataka", ["Whitefield", "Electronic City"]),
    "mumbai": ("Maharashtra", ["Navi Mumbai", "Thane"]),
    "delhi": ("Delhi", ["Noida", "Gurugram"]),
    "hyderabad": ("Telangana", ["Secunderabad"]),
    "pune": ("Maharashtra", ["Pimpri-Chinchwad"]),
    "chennai": ("Tamil Nadu", ["Tambaram", "Chengalpattu"]),
    "kolkata": ("West Bengal", ["Howrah"]),
    "boston": ("Massachusetts", ["Cambridge", "Somerville"]),
    "chicago": ("Illinois", ["Evanston", "Oak Park"]),
    "los angeles": ("California", ["Pasadena", "Santa Monica"]),
}
COUNTRIES = {"india": "in", "united states": "us", "usa": "us", "us": "us",
             "uk": "gb", "united kingdom": "gb", "canada": "ca"}
ALIASES = {"bengaluru": "bangalore", "nyc": "new york city", "gurgaon": "gurugram",
           "bombay": "mumbai", "madras": "chennai", "calcutta": "kolkata",
           "mysuru": "mysore", "sf": "san francisco", "ma": "massachusetts", "il": "illinois",
           "tx": "texas", "ca": "california", "fl": "florida", "wa": "washington",
           "ny": "new york", "usa": "united states", "us": "united states"}


def clean(value):
    return re.sub(r"\s+", " ", value.casefold().replace(" (statewide/region-wide)", "")).strip()


def parts(value):
    words = re.split(r"[,;/|()]|\s+-\s+", clean(value))
    return {ALIASES.get(word.strip(), word.strip()) for word in words if word.strip()}


def city(value):
    key = clean(value).split(",")[0].strip()
    return ALIASES.get(key, key)


def country(value):
    for key in reversed(clean(value).split(",")):
        key = key.strip()
        if key in COUNTRIES:
            return COUNTRIES[key]
        key = ALIASES.get(key, key)
        region = MARKETS.get(key, (key, []))[0].casefold()
        if region in US_STATES:
            return "us"
        if region in INDIA_STATES or key in {"noida", "gurugram", "delhi", "chennai", "kolkata", "mysore"}:
            return "in"
    return None


def scope(target, actual, remote=False):
    key, places = city(target), parts(actual)
    expected, found = country(target), country(actual)
    # Only a list of countries establishes nationwide remote eligibility.
    # A city plus a country can still describe a restricted hiring area.
    if remote and expected and places <= COUNTRIES.keys() | {"remote"}:
        return "local" if any(COUNTRIES.get(p) == expected for p in places) else None
    if expected and found and expected != found:
        return None
    if key in places:
        return "local"
    if key in COUNTRIES and found == expected:
        return "local"
    if remote:
        if places & {"worldwide", "anywhere", "global", "remote worldwide"}:
            return "local"
    region, nearby = MARKETS.get(key, ("", []))
    if places & {item.casefold() for item in nearby}:
        return "nearby"
    if region and region.casefold() in places:
        return "region"
    if key in US_STATES | INDIA_STATES and MARKETS.get(city(actual), ("", []))[0].casefold() == key:
        return "local"
    return None
