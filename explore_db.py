import argparse
import csv
import glob
import os
import re
import sqlite3


def connect_geodatabase(db_path: str) -> sqlite3.Connection:
    return sqlite3.connect(db_path)


def get_table_name(conn: sqlite3.Connection) -> str:
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
        "AND name NOT LIKE 'GDB_%' ORDER BY name"
    )
    tables = [row[0] for row in cursor.fetchall()]
    if not tables:
        raise RuntimeError("No user tables found in geodatabase")
    return tables[0]


def unique_single_values(conn: sqlite3.Connection, table: str, column: str) -> list[str]:
    cursor = conn.execute(
        f"SELECT DISTINCT [{column}] FROM [{table}] WHERE [{column}] IS NOT NULL ORDER BY [{column}]"
    )
    return [row[0] for row in cursor.fetchall()]


def unique_compound_values(conn: sqlite3.Connection, table: str, column: str) -> list[str]:
    cursor = conn.execute(
        f"SELECT [{column}] FROM [{table}] WHERE [{column}] IS NOT NULL"
    )
    type_set = set()
    percentage_pattern = re.compile(r'\s*\(\d+\.?\d*%\)\s*$')
    for (raw,) in cursor:
        for entry in raw.split('; '):
            type_name = percentage_pattern.sub('', entry).strip()
            if type_name:
                type_set.add(type_name)
    return sorted(type_set)


def export_unique_types(db_path: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    conn = connect_geodatabase(db_path)
    table = get_table_name(conn)

    single_columns = {
        'dominant_hlc_legend': 'DominantHLCLegend',
        'dominant_type': 'DominantType',
    }
    compound_columns = {
        'all_hlc_types': 'AllHLCTypes',
        'all_nhlc_types': 'AllNHLCTypes',
    }

    for filename, column in single_columns.items():
        values = unique_single_values(conn, table, column)
        _write_csv(os.path.join(output_dir, f'{filename}.csv'), values)
        print(f'{column}: {len(values)} unique values')

    for filename, column in compound_columns.items():
        values = unique_compound_values(conn, table, column)
        _write_csv(os.path.join(output_dir, f'{filename}.csv'), values)
        print(f'{column}: {len(values)} unique types')

    conn.close()


def _write_csv(path: str, values: list[str]) -> None:
    with open(path, 'w', newline='', encoding='utf-8') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['type'])
        writer.writerows([[v] for v in values])


def _default_db_path() -> str:
    matches = glob.glob('data/*.geodatabase')
    if not matches:
        raise FileNotFoundError('No .geodatabase file found in data/')
    return matches[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export unique HLC landscape types from geodatabase')
    parser.add_argument('--db', default=None, help='Path to .geodatabase file')
    parser.add_argument('--output-dir', default='data/unique_types/', help='Output directory for CSVs')
    args = parser.parse_args()

    db_path = args.db or _default_db_path()
    export_unique_types(db_path, args.output_dir)
