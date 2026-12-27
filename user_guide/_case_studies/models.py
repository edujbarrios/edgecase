"""The flights semantic model of the case studies, as the warehouse has it and with its roles named.

The case study of ambiguous joins builds both, step by step; the other case studies import them.
"""

import copy

import edgecase as ec


def joins(name, source, target, column, key):
    return {
        "name": name,
        "from": source,
        "to": target,
        "from_columns": [column],
        "to_columns": [key],
    }


model = ec.read_ossie(ec.ossie_example("flights.semantic_model"))
keys = {
    "AIRPORT": ["code"],
    "CARRIER": ["code"],
    "AIRCRAFT": ["tail_nr"],
    "ROUTE": ["id"],
    "FLIGHT": ["id"],
    "RUNWAY": ["airport_code", "designator"],
}
for dataset in model["datasets"]:
    dataset["primary_key"] = keys[dataset["name"]]
model["relationships"] = [
    joins("runway_airport", "RUNWAY", "AIRPORT", "airport_code", "code"),
    joins("aircraft_carrier", "AIRCRAFT", "CARRIER", "carrier_code", "code"),
    joins("flight_carrier", "FLIGHT", "CARRIER", "carrier_code", "code"),
    joins("flight_aircraft", "FLIGHT", "AIRCRAFT", "tail_nr", "tail_nr"),
    joins("flight_route", "FLIGHT", "ROUTE", "route_id", "id"),
    joins("route_origin", "ROUTE", "AIRPORT", "orig_airport_code", "code"),
    joins("route_destination", "ROUTE", "AIRPORT", "dest_airport_code", "code"),
]

fixed = copy.deepcopy(model)
by_name = {dataset["name"]: dataset for dataset in fixed["datasets"]}
for name, table in [("ORIGIN", "AIRPORT"), ("DESTINATION", "AIRPORT"), ("OWNER", "CARRIER")]:
    fixed["datasets"].append({**copy.deepcopy(by_name[table]), "name": name})
fixed["relationships"] = [
    joins("runway_airport", "RUNWAY", "AIRPORT", "airport_code", "code"),
    joins("aircraft_owner", "AIRCRAFT", "OWNER", "carrier_code", "code"),
    joins("flight_carrier", "FLIGHT", "CARRIER", "carrier_code", "code"),
    joins("flight_aircraft", "FLIGHT", "AIRCRAFT", "tail_nr", "tail_nr"),
    joins("flight_route", "FLIGHT", "ROUTE", "route_id", "id"),
    joins("route_origin", "ROUTE", "ORIGIN", "orig_airport_code", "code"),
    joins("route_destination", "ROUTE", "DESTINATION", "dest_airport_code", "code"),
]
by_name["FLIGHT"]["metrics"] = [{"name": "mean_delay", "expression": {"sql": "AVG(dep_delay)"}}]
