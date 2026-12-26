"""Check `Graph.validate()` against pySHACL, on the shapes of Apache Ossie's SHACL converter.

Run it by hand, from the repository's root, with pySHACL and rdflib installed beside edgecase:

    python scripts/compare_pyshacl.py [--converter-python PYTHON]

The SHACL converter of Apache Ossie Converters (https://github.com/apache/ossie-converters,
`shacl/`) makes an ontology into SHACL shapes, through LinkML: a node shape for each concept, with
a property shape for each of its relationships, and a class of its own for a link with more than
one other role. Its shapes of the flights, people and SAP business partner examples, and of a shop
ontology of EdgeCase's own, open and closed, are in tests/data/ossie/converters/shacl/. In each
case a graph as `materialize()` makes them, conforming or with violations put in, is checked by
`validate()` and, written by `to_rdf()`, by pySHACL against the shapes, and the violations each
finds are compared as a rule, what it comes from (as `validate()` gives it) and a node.

The RDF is first put into the converter's terms: a predicate becomes the path of the property
shape of the relationship of that name, among the subject's concepts; a link with more than one
other role, a node of the type `Concept.relationship` or a struct or an edge with attributes in
the graph, becomes a node of the relationship's class, with a triple from the entity and one for
each other role; a value of an enumeration becomes the IRI of its member; each `extends` becomes
an `rdfs:subClassOf` triple, which `sh:class` follows; and an integer or a float becomes a
decimal or a double where its relationship's is, as `validate()` lets any number pass for a
Decimal or a Float. The `sources` and `derived` that `materialize()` and `derive()` note are
left out.

Some violations only one side can find, and each case lists those it expects, with the reason:
SHACL Core can't say that no two objects share a value, the converter drops what LinkML can't
hold, and a shape checks only the nodes of its class and the triples, which have no attributes.
Each case passes when the violations they share and those only one finds are as expected.

With `--converter-python`, the Python of an environment the converter is installed in, the shapes
are made again from the ontologies, compared with those in tests/data/, and used instead.
"""

from __future__ import annotations

import argparse
import datetime
import decimal
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from urllib.parse import unquote

import edgecase as ec
import polars as pl
import pyshacl
import rdflib
from rdflib.collection import Collection
from rdflib.namespace import RDF, RDFS, SH, XSD

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests" / "data" / "ossie" / "examples"
SHAPES = ROOT / "tests" / "data" / "ossie" / "converters" / "shacl"
ONTOLOGIES = {
    "flights": EXAMPLES / "flights.ontology.yaml",
    "people": EXAMPLES / "people.ontology.yaml",
    "sap_business_partner": EXAMPLES / "sap_business_partner.ontology.yaml",
    "shop": SHAPES / "shop.ontology.yaml",
}
NUMBERS = {XSD.integer, XSD.decimal, XSD.double}
RULES = {
    "MaxCountConstraintComponent": "multiplicity",
    "ClassConstraintComponent": "endpoint",
    "DatatypeConstraintComponent": "datatype",
    "ClosedConstraintComponent": "undeclared",
}
RANGES = {"MinInclusive", "MaxInclusive", "MinExclusive", "MaxExclusive", "MaxLength", "In"}
UNDECLARED = re.compile(r"has the (?:attribute|rel) (\S+), .*: (.+)$")

# The reasons for what only one side finds
UNIQUE = "SHACL Core can't say that no two objects share a value"
DROPPED = "the converter drops the constraints LinkML can't hold"
UNTARGETED = "a shape checks the nodes of its class, so not a node of no concept"
EDGE = "triples have no attributes, so an edge's aren't checked"
FROM = (
    "an edge from a node whose concept lacks its relationship is an endpoint violation to "
    "validate(), and to a closed shape a property it doesn't declare"
)
CONVERT = """\
import pathlib, sys, warnings
from ossie_ontology.parser import OssieParser
from ossie_shacl import OssieToShaclConverter
warnings.simplefilter("ignore")
spec = OssieParser.load_data(pathlib.Path(sys.argv[1]))
closed = sys.argv[3] == "closed"
sys.stdout.write(OssieToShaclConverter.convert_spec(spec, schema_id=sys.argv[2], closed=closed))
"""

failures = 0


def report(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"  {'ok' if ok else 'DIFFERS'}  {name}{f': {detail}' if detail else ''}")


def base(name: str) -> str:
    """The IRI the shapes of an ontology are made under."""
    return f"http://example.org/{name}/"


def snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


class Shapes:
    """The shapes of an ontology, and its concepts, to put a graph's RDF in their terms."""

    def __init__(self, name: str, folder: Path) -> None:
        self.name, self.base = name, base(name)
        self.concepts = {c["name"]: c for c in ec.read_ossie(ONTOLOGIES[name])["concepts"]}
        self.open = rdflib.Graph().parse(folder / f"{name}.shapes.ttl")
        self.closed = rdflib.Graph().parse(folder / f"{name}.closed.shapes.ttl")
        # Each class's property shapes, by the name of the relationship or role
        self.properties: dict[str, dict[str, rdflib.term.Node]] = {}
        for shape, target in self.open.subject_objects(SH.targetClass):
            for prop in self.open.objects(shape, SH.property):
                path = self.local(self.open.value(prop, SH.path))
                self.properties.setdefault(self.local(target), {})[path.split(".")[-1]] = prop

    def local(self, iri) -> str:
        return unquote(str(iri)[len(self.base) :])

    def iri(self, name: str) -> rdflib.URIRef:
        return rdflib.URIRef(self.base + name)

    def value(self, prop, key):
        return self.open.value(prop, key)

    def prop(self, classes, name: str):
        """The property shape of a relationship or role, among the classes of a node."""
        for c in classes:
            props = self.properties.get(c, {})
            found = props.get(name) or props.get(snake(name))
            if found is not None:
                return found
        return None

    def link_class(self, prop) -> str | None:
        """The class of a link with more than one other role, which isn't a concept."""
        cls = self.value(prop, SH["class"])
        if cls is None or self.local(cls) in self.concepts:
            return None
        return self.local(cls)

    def role(self, concept: str, name: str) -> str | None:
        """The concept of the one role of a relationship to a value."""
        for r in self.concepts.get(concept, {}).get("relationships", []):
            roles = r.get("roles") or []
            if r["name"] == name and len(roles) == 1:
                return roles[0]["concept"]
        return None


class Data:
    """A graph's RDF, in the terms of the shapes."""

    def __init__(self, shapes: Shapes, graph: ec.Graph) -> None:
        self.shapes, self.rdf = shapes, rdflib.Graph()
        self.owners: dict[rdflib.term.Node, tuple[str, str]] = {}
        types = {t for ts in graph.get_node_df()["type"].drop_nulls() for t in ts}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = ec.to_rdf(
                graph, base=shapes.base, prefixes={t: f"{shapes.base}{t}:" for t in types}
            )
        self.written = rdflib.Graph().parse(data=text, format="turtle")
        self.nodes = {shapes.local(s): s for s in self.written.subjects(RDF.type, None)}
        for s, p, o in self.written:
            self.triple(s, p, o)
        self.tables(graph)
        for c in shapes.concepts.values():
            for parent in c.get("extends", []):
                if parent in shapes.concepts:
                    self.rdf.add((shapes.iri(c["name"]), RDFS.subClassOf, shapes.iri(parent)))

    def classes(self, node) -> list[str]:
        """A node's classes; the node of a link has its relationship's."""
        out = []
        for t in self.written.objects(node, RDF.type):
            name = self.shapes.local(t)
            concept, _, rel = name.partition(".")
            prop = self.shapes.prop([concept], rel) if rel else None
            out.append(self.shapes.link_class(prop) if prop is not None else name)
        return out

    def triple(self, s, p, o) -> None:
        shapes = self.shapes
        if p == RDF.type:
            concept, _, rel = shapes.local(o).partition(".")
            prop = shapes.prop([concept], rel) if rel else None
            self.rdf.add((s, p, shapes.iri(shapes.link_class(prop)) if prop is not None else o))
            return
        name = shapes.local(p)
        if name in ("sources", "derived"):
            return
        for t in self.written.objects(s, RDF.type):
            concept, _, rel = shapes.local(t).partition(".")
            if rel and name == concept:
                # The edge of a link's node to the entity it's of, from the entity
                link = shapes.prop([concept], rel)
                self.rdf.add((o, shapes.value(link, SH.path), s))
                self.owners[s] = (shapes.local(s), f"{concept}.{rel}")
                return
        prop = shapes.prop(self.classes(s), name)
        if prop is None:
            self.rdf.add((s, p, o))
        elif shapes.link_class(prop) is None:
            self.rdf.add((s, shapes.value(prop, SH.path), self.term(prop, o)))
        # A struct or an edge with attributes is made from the graph's tables

    def term(self, prop, o):
        """A value as the shapes have it: an enumeration's IRI, or a number of their type."""
        shapes = self.shapes
        options = shapes.value(prop, SH["in"])
        if options is not None and isinstance(o, rdflib.Literal):
            members = {str(m).rsplit(".", 1)[-1]: m for m in Collection(shapes.open, options)}
            return members.get(str(o), shapes.iri(f"unknown.{o}"))
        wanted = shapes.value(prop, SH.datatype)
        if (
            isinstance(o, rdflib.Literal)
            and o.datatype in NUMBERS
            and wanted in NUMBERS - {XSD.integer}
        ):
            return rdflib.Literal(str(o.toPython()), datatype=wanted)
        return o

    def link(self, s, prop, owner: tuple[str, str], roles: dict) -> None:
        """A struct or an edge with attributes, as a node of its relationship's class."""
        shapes, node = self.shapes, rdflib.BNode()
        cls = shapes.link_class(prop)
        self.rdf.add((s, shapes.value(prop, SH.path), node))
        self.rdf.add((node, RDF.type, shapes.iri(cls)))
        self.owners[node] = owner
        for role, value in roles.items():
            inner = shapes.prop([cls], role)
            if inner is None or value is None:
                continue
            path = shapes.value(inner, SH.path)
            if isinstance(value, rdflib.term.Node):
                self.rdf.add((node, path, value))
            else:
                self.rdf.add((node, path, self.term(inner, literal(value))))

    def tables(self, graph: ec.Graph) -> None:
        shapes = self.shapes
        for row in graph.get_node_df().iter_rows(named=True):
            s = self.nodes.get(row["label"])
            if s is None:
                continue
            for name, values in row.items():
                prop = shapes.prop(self.classes(s), name)
                if prop is None or shapes.link_class(prop) is None or values is None:
                    continue
                for value in values if isinstance(values, list) else [values]:
                    concept = shapes.local(shapes.value(prop, SH.path)).split(".")[0]
                    self.link(s, prop, (row["label"], f"{concept}.{name}"), value)
        for row in graph.get_edge_df(labels=True).iter_rows(named=True):
            s, o = self.nodes.get(row["source"]), self.nodes.get(row["target"])
            prop = shapes.prop(self.classes(s), row["rel"]) if s is not None else None
            if prop is None or shapes.link_class(prop) is None:
                continue
            concept = shapes.local(shapes.value(prop, SH.path)).split(".")[0]
            target = next(iter(self.classes(o)), "")
            roles = {k: v for k, v in row.items() if k not in ("id", "source", "target", "rel")}
            self.link(s, prop, (row["source"], f"{concept}.{row['rel']}"), {target: o, **roles})


def literal(value) -> rdflib.Literal:
    if isinstance(value, bool | int | float | decimal.Decimal | datetime.date):
        return rdflib.Literal(value)
    return rdflib.Literal(str(value))


def theirs(shapes: Shapes, graph: ec.Graph, closed: bool) -> set[tuple]:
    """pySHACL's violations, as validate()'s rule, what it comes from, and node."""
    data = Data(shapes, graph)
    _, results, _ = pyshacl.validate(data.rdf, shacl_graph=shapes.closed if closed else shapes.open)
    out = set()
    for result in results.subjects(RDF.type, SH.ValidationResult):
        component = str(results.value(result, SH.sourceConstraintComponent)).split("#")[1]
        kind = component.removesuffix("ConstraintComponent")
        focus = results.value(result, SH.focusNode)
        path = shapes.local(results.value(result, SH.resultPath))
        concept, _, name = path.rpartition(".")
        rule = RULES.get(component, kind)
        if focus in data.owners:
            # A role of a link: a missing one is an entity the link lacks
            node, declared = data.owners[focus]
            out.add(("endpoint" if kind == "MinCount" else rule, declared, node))
            continue
        node = shapes.local(focus)
        if rule == "undeclared":
            out.add((rule, path, node))
        elif kind == "MinCount":
            # One minimum count stands for both a part of an identifier and a requires of it
            c = shapes.concepts[concept]
            if name in c.get("identify_by", []):
                out.add(("identifier", concept, node))
            if name not in c.get("identify_by", []) or path in c.get("requires", []):
                out.add(("requires", concept, node))
        elif kind in RANGES:
            out.add(("requires", shapes.role(concept, name) or path, node))
        else:
            out.add((rule, path, node))
    return out


def mine(graph: ec.Graph, ontology: Path, closed: bool) -> set[tuple]:
    """validate()'s violations; a row of a whole column, or of the ontology, has no node."""
    out = set()
    found = graph.validate(ontology, closed=closed)
    for rule, declared, node, source, message in found.select(
        "rule", "declared", "node", "source", "message"
    ).iter_rows():
        match = UNDECLARED.search(message) if rule == "undeclared" else None
        if match:
            for each in match.group(2).split(", "):
                out.add((rule, match.group(1), each.split(" -> ")[0]))
        elif rule == "undeclared":
            out.add((rule, "type", message.rsplit(": ", 1)[1]))
        else:
            out.add((rule, declared, node or source))
    return out


def compare(shapes: Shapes, name: str, graph: ec.Graph, closed=False, only=()) -> None:
    """Compare the two, expecting `only`: (side, rule, declared, node, reason) for each."""
    a, b = mine(graph, ONTOLOGIES[shapes.name], closed), theirs(shapes, graph, closed)
    # A row of validate() with no node stands for theirs of what it comes from, on any node
    whole = {(rule, declared) for rule, declared, node in a if node is None}
    covered = {t for t in b if t[:2] in whole}
    a -= {t for t in a if t[2] is None and any(c[:2] == t[:2] for c in covered)}
    both = (a & b) | covered
    found = {("validate", *t) for t in a - b} | {("pyshacl", *t) for t in b - both}
    expected = {t[:4] for t in only}
    ok = found == expected
    reasons = sorted({t[4] for t in only})
    detail = f"{len(both)} found by both"
    if expected:
        detail += f", {len(expected)} by one only, as expected ({'; '.join(reasons)})"
    if not ok:
        detail += "".join(f"\n      unexpected {t}" for t in sorted(found - expected, key=str))
        detail += "".join(f"\n      missing {t}" for t in sorted(expected - found, key=str))
    report(name, ok, detail)


# =============================================================================
# The cases
# =============================================================================


def flights(shapes: Shapes) -> None:
    def graph(tables=None) -> ec.Graph:
        tables = tables or ec.flights_tables(50, seed=0)
        return ec.materialize(EXAMPLES / "flights.mapping.yaml", tables)

    labels = graph().get_node_df()["label"].to_list()
    route = [label for label in labels if label.startswith("Route:")][1]
    aircraft = [label for label in labels if label.startswith("Aircraft:")][0]
    compare(shapes, "conforms", graph())
    compare(shapes, "conforms, closed", graph(), closed=True)
    compare(
        shapes, "a flight on two routes", graph().add_edge("Flight:0000001", route, rel="route")
    )
    compare(
        shapes,
        "an airport as a flight's aircraft",
        graph().add_edge("Flight:0000002", "Airport:ATL", rel="aircraft"),
    )
    compare(
        shapes,
        "an aircraft of an airport, closed",
        graph().add_edge("Airport:ATL", "Airport:BOS", rel="aircraft"),
        closed=True,
        only=[
            ("validate", "endpoint", "Flight.aircraft", "Airport:ATL", FROM),
            ("pyshacl", "undeclared", "aircraft", "Airport:ATL", FROM),
        ],
    )
    compare(
        shapes,
        "an airport without its code",
        graph().add_node("Airport:X", type="Airport", latitude=1.0, longitude=2.0),
    )
    g = graph()
    g.set_node_attrs("code", "ATL", nodes=["Airport:BOS"])
    compare(
        shapes,
        "two airports of one code",
        g,
        only=[
            ("validate", "identifier", "Airport", "Airport:ATL", UNIQUE),
            ("validate", "identifier", "Airport", "Airport:BOS", UNIQUE),
            ("validate", "multiplicity", "Airport.code", None, UNIQUE),
        ],
    )
    g = graph()
    g.set_node_attrs("distance", "far", nodes=["Flight:0000003"])
    g.set_node_attrs("number_of_seats", 180.5, nodes=[aircraft])
    g.set_node_attrs("name", [["American", "AA"]], nodes=["Carrier:AA"])
    g.set_node_attrs("latitude", 95.0, nodes=["Airport:ATL"])
    compare(shapes, "a distance, seats, two names and a latitude", g)

    tables = ec.flights_tables(50, seed=0)
    tables["AIRPORT"] = tables["AIRPORT"].with_columns(
        longitude=pl.when(pl.col("code") == "BOS").then(None).otherwise("longitude"),
    )
    tables["FLIGHT"] = tables["FLIGHT"].with_columns(
        cancel_code=pl.when(pl.int_range(pl.len()) == 2).then(pl.lit("Z")).otherwise("cancel_code"),
        scheduled_arrival=pl.when(pl.int_range(pl.len()) == 3)
        .then(pl.col("scheduled_departure") - pl.duration(minutes=5))
        .otherwise("scheduled_arrival"),
    )
    compare(
        shapes,
        "a missing longitude, a cancelation code and an early arrival",
        graph(tables),
        only=[("validate", "requires", "Flight.scheduled_departure", "Flight:0000004", DROPPED)],
    )
    g = (
        graph()
        .add_node("stray", type="Gate", gate_nr=4)
        .add_node("untyped")
        .add_edge("untyped", "stray", rel="near", meters=3)
        .add_edge("Flight:0000001", "Airport:ATL", rel="departure", note="x")
    )
    g.set_node_attrs("color", "red", nodes=["Airport:ATL"])
    compare(
        shapes,
        "what the ontology doesn't declare, closed",
        g,
        closed=True,
        only=[
            ("validate", "endpoint", "Route.departure", "Flight:0000001", FROM),
            ("pyshacl", "undeclared", "departure", "Flight:0000001", FROM),
            ("validate", "undeclared", "type", "untyped", UNTARGETED),
            ("validate", "undeclared", "type", "stray", UNTARGETED),
            ("validate", "undeclared", "gate_nr", "stray", UNTARGETED),
            ("validate", "undeclared", "near", "untyped", UNTARGETED),
            ("validate", "undeclared", "meters", "untyped", EDGE),
            ("validate", "undeclared", "note", "Flight:0000001", EDGE),
        ],
    )


def people(shapes: Shapes) -> None:
    def graph(status="ACTIVE", manager=None) -> ec.Graph:
        tables = {
            "EMPLOYEE": pl.DataFrame(
                {
                    "EMPLOYEE_ID": ["e1", "e2", "e3", "e4"],
                    "STATUS": ["ACTIVE", status, "ON_LEAVE", "TERMINATED"],
                    "DEPARTMENT_CODE": ["ENG", "ENG", "OPS", "OPS"],
                    "MANAGER_ID": [None, "e1", manager or "e1", "e2"],
                }
            ),
            "DEPARTMENT": pl.DataFrame(
                {"DEPARTMENT_CODE": ["ENG", "OPS"], "DEPARTMENT_NAME": ["Eng", "Ops"]}
            ),
            "EMPLOYEE_EXIT": pl.DataFrame(
                {
                    "EMPLOYEE_ID": ["e4"],
                    "EXIT_DATE": [datetime.date(2026, 3, 1)],
                    "REGRETTABLE": [True],
                }
            ),
        }
        return ec.materialize(EXAMPLES / "people.mapping.yaml", tables)

    compare(shapes, "conforms, closed", graph(), closed=True)
    compare(
        shapes,
        "a status of no member, and a manager of themself",
        graph(status="RETIRED", manager="e3"),
        only=[("validate", "requires", "Employee.reports_to", "Employee:e3", DROPPED)],
    )
    compare(
        shapes,
        "an employee working in an employee, and an exit of no one",
        graph()
        .add_edge("Employee:e1", "Employee:e2", rel="works_in")
        .add_node("ExitEvent:x", type="ExitEvent", exit_date=datetime.date(2026, 4, 1)),
    )


def sap_business_partner(shapes: Shapes) -> None:
    ontology = ONTOLOGIES["sap_business_partner"]

    def graph(areas: int = 0, country="DE", category="1", org="1010") -> ec.Graph:
        tables = {
            "BUSINESS_PARTNER": pl.DataFrame(
                {
                    "BP_NUMBER": ["1000", "1001", "1002"],
                    "BP_CATEGORY": [category, "2", "2"],
                    "BP_FULL_NAME": ["Ann Lee", "Acme", "Globex"],
                    "COUNTRY": [country, "US", "FR"],
                }
            ),
            "CUSTOMER": pl.DataFrame(
                {"BUSINESS_PARTNER": ["1001", "1002"], "CUSTOMER": ["C1", "C2"]}
            ),
            "CUSTOMER_SALES_AREA": pl.DataFrame(
                {
                    "BUSINESS_PARTNER": ["1001", "1002"],
                    "SALES_ORG": [org, "1010"],
                    "DISTR_CHANNEL": ["10", "10"],
                    "DIVISION": ["00", "00"],
                    "DELIVERY_BLOCK": ["", "01"],
                }
            ).head(areas),
        }
        g = ec.materialize(EXAMPLES / "sap_business_partner.mapping.yaml", tables)
        return g.derive(ontology)

    compare(shapes, "conforms, closed", graph(), closed=True)
    compare(
        shapes,
        "values too long, and a category of no member",
        graph(country="GERMANY", category="9"),
    )
    # The sales areas' customers are nodes of their own, Customer:1001 beside
    # BusinessPartner:1001, the same partner by its nr
    compare(
        shapes,
        "sales areas, too long an organization",
        graph(areas=2, org="10100"),
        only=[
            *(
                ("validate", "identifier", "Customer", node, UNIQUE)
                for node in ["BusinessPartner:1001", "BusinessPartner:1002"]
                + ["Customer:1001", "Customer:1002"]
            ),
            ("validate", "multiplicity", "BusinessPartner.nr", None, UNIQUE),
        ],
    )


def shop(shapes: Shapes) -> None:
    def graph(
        store="Store:s1", product="Product:p1", stars=5, zip_code="0150", quantity=2
    ) -> ec.Graph:
        g = ec.Graph(directed=True)
        g.add_node("Customer:1", type=["Customer"], nr=1, email=["a@x.org", "b@x.org"])
        g.set_node_attrs("joined", datetime.date(2026, 1, 1), nodes=["Customer:1"])
        g.set_node_attrs("credit", decimal.Decimal("1.50"), nodes=["Customer:1"])
        g.set_node_attrs("vip", True, nodes=["Customer:1"])
        g.set_node_attrs("lives_at", [[{"city": "Oslo", "zip": zip_code}]], nodes=["Customer:1"])
        g.add_node("Customer:2", type=["Customer"], nr=2)
        for sku in ["p1", "p2"]:
            g.add_node(f"Product:{sku}", type=["Product"], sku=sku)
        for code in ["s1", "s2"]:
            g.add_node(f"Store:{code}", type=["Store"], code=code)
        g.add_edge("Customer:1", product, rel="bought", quantity=quantity)
        g.add_edge("Customer:2", "Product:p2", rel="bought", quantity=1)
        g.add_node("Customer.rated:1", type=["Customer.rated"], stars=stars)
        g.add_edge("Customer.rated:1", "Customer:1", rel="Customer")
        g.add_edge("Customer.rated:1", "Product:p1", rel="Product")
        if store is not None:
            g.add_edge("Customer.rated:1", store, rel="Store")
        return g

    compare(shapes, "conforms, closed", graph(), closed=True)
    compare(shapes, "a rating at no store", graph(store=None))
    compare(shapes, "a rating at a product", graph(store="Product:p2"))
    compare(shapes, "a purchase of a store", graph(product="Store:s1"))
    compare(shapes, "half a star", graph(stars=4.5))
    compare(shapes, "an address without its zip", graph(zip_code=None))
    compare(shapes, "a rating of no stars", graph(stars=None))
    compare(shapes, "a purchase of no quantity", graph(quantity=None))


CASES = {
    "flights": flights,
    "people": people,
    "sap_business_partner": sap_business_partner,
    "shop": shop,
}


def regenerate(python: str, folder: Path) -> None:
    """Make the shapes again with the converter, and compare them with those in tests/data."""
    print("the converter's shapes")
    for name, ontology in ONTOLOGIES.items():
        for kind in ("open", "closed"):
            file = f"{name}.shapes.ttl" if kind == "open" else f"{name}.closed.shapes.ttl"
            made = subprocess.run(
                [python, "-c", CONVERT, str(ontology), base(name), kind],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            (folder / file).write_text(made)
            report(f"{file}, as in tests/data", made == (SHAPES / file).read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--converter-python", help="the Python of an environment with the SHACL converter"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as made:
        folder = SHAPES
        if args.converter_python is not None:
            folder = Path(made)
            regenerate(args.converter_python, folder)
        for name, cases in CASES.items():
            print(name)
            cases(Shapes(name, folder))
    print("All match." if not failures else f"{failures} differ.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
