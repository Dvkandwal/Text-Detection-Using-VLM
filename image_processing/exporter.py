from pathlib import Path
from typing import Dict, List
import pandas as pd


class ResultExporter:
    def __init__(self, csv_path: str, excel_path: str):
        self.csv_path = Path(csv_path)
        self.excel_path = Path(excel_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    def append_batch(self, rows: List[Dict]) -> None:
        if not rows:
            return
        df_new = pd.DataFrame(rows)
        write_header = not self.csv_path.exists()
        df_new.to_csv(self.csv_path, mode="a", header=write_header, index=False, encoding="utf-8-sig")

    def finalize_excel(self) -> None:
        if not self.csv_path.exists():
            return
        df = pd.read_csv(self.csv_path, encoding="utf-8-sig")
        with pd.ExcelWriter(self.excel_path, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="OCR_Results")
            ws = writer.sheets["OCR_Results"]
            for col in ws.columns:
                max_len = max(len(str(cell.value or "")) for cell in col)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 60)