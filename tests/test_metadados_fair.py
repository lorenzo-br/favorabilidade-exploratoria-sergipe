import csv
import json
import math
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/base_compilada"
CSVW = BASE / "csvw-metadata.json"
QUADRANTES = ROOT / "reference/quadrantes_grade_independente.csv"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def column_names(value):
    return (value,) if isinstance(value, str) else tuple(value)


def parse_cell(s, column, null):
    if s in null:
        if column.get("required"):
            raise ValueError("valor obrigatório ausente")
        return None
    kind = column["datatype"]
    if isinstance(kind, dict) and kind["base"] == "boolean":
        yes, no = kind["format"].split("|")
        return {yes: True, no: False}[s]
    value = {"string": str, "integer": int, "double": float}[kind](s)
    if kind == "double" and not math.isfinite(value):
        raise ValueError("valor numérico não finito")
    return value


class TestMetadadosFair(unittest.TestCase):
    def test_csvw_descreve_arquivos_campos_e_relacoes(self):
        metadata = load_json(CSVW)
        tables = metadata["tables"]
        paths = [(BASE / t["url"]).resolve() for t in tables]
        self.assertCountEqual(paths, [*BASE.glob("*.csv"), QUADRANTES])
        all_rows = {}
        for table in tables:
            schema = table["tableSchema"]
            columns = schema["columns"]
            names = [column["name"] for column in columns]
            with self.subTest(table=table["url"]), (BASE / table["url"]).open(
                encoding=metadata["dialect"]["encoding"], newline=""
            ) as source:
                reader = csv.reader(source, delimiter=metadata["dialect"]["delimiter"])
                self.assertEqual(next(reader), names)
                rows = []
                for cells in reader:
                    self.assertEqual(len(cells), len(columns))
                    try:
                        row = {c["name"]: parse_cell(s, c, metadata["null"]) for c, s in zip(columns, cells)}
                    except (ValueError, KeyError) as exc:
                        self.fail(f"Linha {reader.line_num}: {exc}")
                    rows.append(row)
                all_rows[table["url"]] = rows
                if "primaryKey" in schema:
                    key = column_names(schema["primaryKey"])
                    primary = [tuple(row[c] for c in key) for row in rows]
                    self.assertTrue(all(None not in values for values in primary))
                    self.assertEqual(len(primary), len(set(primary)))
        for table in tables:
            for key in table["tableSchema"].get("foreignKeys", ()):
                reference = key["reference"]
                dest = column_names(reference["columnReference"])
                target = {tuple(row[c] for c in dest) for row in all_rows[reference["resource"]]}
                orig = column_names(key["columnReference"])
                contained = {tuple(row[c] for c in orig) for row in all_rows[table["url"]]}
                self.assertTrue(contained <= target, msg=table["url"])

    def test_catalogo_cobre_as_distribuicoes_da_base(self):
        graph = load_json(ROOT / "metadados.jsonld")["@graph"]
        nodes = {node["@id"]: node for node in graph}
        self.assertEqual(len(nodes), len(graph))
        record = nodes["metadados.jsonld"]
        dataset = nodes[record["foaf:primaryTopic"]["@id"]]
        self.assertEqual(dataset["@type"], "dcat:Dataset")
        self.assertIn(dataset["dct:accessRights"]["@id"], nodes)
        self.assertIn(dataset["dct:rights"]["@id"], nodes)
        self.assertIn(dataset["dct:provenance"]["@id"], nodes)
        paths = []
        for link in dataset["dcat:distribution"]:
            dist = nodes[link["@id"]]
            path = ROOT / dist["dcat:downloadURL"]["@id"]
            self.assertEqual(path.stat().st_size, int(dist["dcat:byteSize"]["@value"]))
            paths.append(path)
        self.assertCountEqual(paths, [
            *BASE.glob("*.csv"), QUADRANTES,
            *ROOT.glob("reference/*_independente*.tif"), ROOT / "reference/recorte_utilizado.geojson",
        ])


if __name__ == "__main__":
    unittest.main()
