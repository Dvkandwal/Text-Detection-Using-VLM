from pathlib import Path
import yaml
from tqdm import tqdm

from logger import setup_logger
from loader import BatchLoader
from vlm_extractor import VLMFormExtractor
from exporter import ResultExporter


def run_pipeline(config_path: str = str(Path(__file__).resolve().parent / "image.yml")) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger = setup_logger(cfg["paths"]["log_file"])
    loader = BatchLoader(
        cfg["paths"]["input_dir"],
        cfg["processing"]["supported_extensions"],
        cfg["paths"]["checkpoint_file"],
    )

    pending = loader.get_pending_images()
    if not pending:
        logger.info("No new images to process.")
        return

    logger.info(
        f"Found {len(pending)} pending images. Initializing VLM backend: {cfg['vlm']['backend']}..."
    )
    extractor = VLMFormExtractor(cfg["vlm"])
    exporter = ResultExporter(cfg["paths"]["csv_output"], cfg["paths"]["excel_output"])
    batch_size = cfg["processing"]["batch_size"]

    batch_rows = []
    for img_path in tqdm(pending, desc="Extracting Weights"):
        try:
            data = extractor.extract(str(img_path))
            weight = data.get("weight_kg")
        except Exception as exc:
            logger.error(f"Failed on {img_path.name}: {exc}")
            weight = None

        batch_rows.append({
            "Image Name": img_path.name,
            "Weight (kg)": weight,
        })
        loader.mark_processed(img_path.name)

        if len(batch_rows) >= batch_size:
            exporter.append_batch(batch_rows)
            exporter.finalize_excel()
            batch_rows.clear()

    if batch_rows:
        exporter.append_batch(batch_rows)

    exporter.finalize_excel()
    logger.info(f"Completed. Results saved to {cfg['paths']['excel_output']}")


if __name__ == "__main__":
    run_pipeline()