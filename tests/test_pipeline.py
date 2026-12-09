#!/usr/bin/env python3
"""Local unit/integration test with temporary *synthetic* data, not research findings."""
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import sys
import zipfile
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_bts

rows = [
    {"FlightDate": "2025-01-01", "Reporting_Airline": "DL", "Origin": "ATL", "Dest": "BOS", "DayOfWeek": 3, "CRSDepTime": 930, "CRSArrTime": 1200, "CRSElapsedTime": 150, "Distance": 960, "Cancelled": 0, "Diverted": 0, "ArrDelay": 30},
    {"FlightDate": "2025-01-02", "Reporting_Airline": "DL", "Origin": "ATL", "Dest": "BOS", "DayOfWeek": 4, "CRSDepTime": 930, "CRSArrTime": 1200, "CRSElapsedTime": 150, "Distance": 960, "Cancelled": 0, "Diverted": 0, "ArrDelay": 5},
    {"FlightDate": "2025-01-03", "Reporting_Airline": "DL", "Origin": "ATL", "Dest": "BOS", "DayOfWeek": 5, "CRSDepTime": 930, "CRSArrTime": 1200, "CRSElapsedTime": 150, "Distance": 960, "Cancelled": 1, "Diverted": 0, "ArrDelay": None},
    {"FlightDate": "2025-01-04", "Reporting_Airline": "DL", "Origin": "ATL", "Dest": "BOS", "DayOfWeek": 6, "CRSDepTime": 930, "CRSArrTime": 1200, "CRSElapsedTime": 150, "Distance": 960, "Cancelled": 0, "Diverted": 1, "ArrDelay": None},
    {"FlightDate": "2025-01-05", "Reporting_Airline": "DL", "Origin": "PHL", "Dest": "BOS", "DayOfWeek": 7, "CRSDepTime": 930, "CRSArrTime": 1200, "CRSElapsedTime": 150, "Distance": 960, "Cancelled": 0, "Diverted": 0, "ArrDelay": 40},
]

def main():
    with TemporaryDirectory() as td:
        p = Path(td)
        zpath = p / 'test_2025_01.zip'
        csv = pd.DataFrame(rows).to_csv(index=False)
        with zipfile.ZipFile(zpath, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('T_ONTIME_REPORTING.csv', csv)
        summary = {}
        from collections import defaultdict
        summary = defaultdict(int)
        airports = defaultdict(lambda: defaultdict(int))
        out = p / 'processed.csv'
        detail, _ = prepare_bts.process_month(1, zpath, out, True, airports, chunksize=2)
        df = pd.read_csv(out)
        assert detail['all_reporting_flights'] == 5, detail
        assert detail['selected_origin_flights'] == 4, detail
        assert detail['cancelled'] == 1, detail
        assert detail['diverted'] == 1, detail
        assert detail['model_eligible_flights'] == 2, detail
        assert detail['late_arrivals_15plus'] == 1, detail
        assert list(df['late_arrival_15plus']) == [1,0], df
        assert set(df.columns) == set(prepare_bts.MODEL_COLUMNS)
    print('PASS: synthetic unit test only; no real BTS results generated')

if __name__ == '__main__':
    main()
