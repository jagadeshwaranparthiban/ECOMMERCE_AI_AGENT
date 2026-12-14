import csv
import io
import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

REQUIRED_CSV_COLUMNS = ("name", "description", "category", "price")
MAX_BULK_PRODUCTS = 10_000
MAX_DESCRIPTION_WORDS = 15
MAX_CSV_BYTES = 10 * 1024 * 1024  # 10 MB
STAGED_UPLOAD_TTL_SECONDS = 60 * 60  # 1 hour
MAX_REPORTED_ROW_ERRORS = 10


class BulkCsvValidationError(ValueError):
    """Raised when an uploaded product CSV fails structural or row validation."""


@dataclass
class BulkCsvParseResult:
    products: list[dict[str, str]]
    extra_columns: list[str]


@dataclass
class StagedBulkUpload:
    upload_id: str
    filename: str
    count: int
    extra_columns: list[str]
    sample_products: list[dict[str, str]]


def get_bulk_upload_dir() -> Path:
    configured = os.getenv("BULK_UPLOAD_DIR")
    base_dir = (
        Path(configured)
        if configured
        else Path(tempfile.gettempdir()) / "ecommerce_ai_agent_bulk_uploads"
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def _staged_file_path(upload_id: str) -> Path:
    # Restrict upload_id to UUID format to prevent path traversal.
    parsed = uuid.UUID(upload_id)
    return get_bulk_upload_dir() / f"{parsed}.json"


def normalize_product_name(raw_name: str) -> str:
    """Collapse extra whitespace and format a product name in title case."""
    return " ".join(raw_name.split()).title()


def parse_and_validate_products_csv(raw_bytes: bytes) -> BulkCsvParseResult:
    """Parse and validate CSV bytes into a list of ProductRequestDto dicts."""
    if not raw_bytes:
        raise BulkCsvValidationError("Uploaded CSV file is empty.")

    if len(raw_bytes) > MAX_CSV_BYTES:
        raise BulkCsvValidationError(
            f"Uploaded CSV file exceeds the {MAX_CSV_BYTES // (1024 * 1024)} MB size limit."
        )

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BulkCsvValidationError(
            "Uploaded CSV file must be UTF-8 encoded."
        ) from exc

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise BulkCsvValidationError("Uploaded CSV file is missing a header row.")

    normalized_headers: dict[str, str] = {}
    extra_columns: list[str] = []
    for raw_header in reader.fieldnames:
        if raw_header is None:
            continue
        normalized = raw_header.strip().lower()
        if normalized in REQUIRED_CSV_COLUMNS:
            if normalized in normalized_headers:
                raise BulkCsvValidationError(
                    f"Duplicate required CSV column found: '{normalized}'."
                )
            normalized_headers[normalized] = raw_header
        elif raw_header.strip():
            extra_columns.append(raw_header.strip())

    missing_columns = [
        col for col in REQUIRED_CSV_COLUMNS if col not in normalized_headers
    ]
    if missing_columns:
        raise BulkCsvValidationError(
            "CSV is missing required column(s): "
            + ", ".join(missing_columns)
            + ". Required columns are: name, description, category, price."
        )

    products: list[dict[str, str]] = []
    row_errors: list[str] = []

    for row_num, row in enumerate(reader, start=2):
        # Skip completely blank lines
        if all((value is None or not str(value).strip()) for value in row.values()):
            continue

        if len(products) >= MAX_BULK_PRODUCTS:
            raise BulkCsvValidationError(
                f"CSV exceeds the maximum limit of {MAX_BULK_PRODUCTS} products per upload."
            )

        name = normalize_product_name(row.get(normalized_headers["name"]) or "")
        description = (row.get(normalized_headers["description"]) or "").strip()
        category = (row.get(normalized_headers["category"]) or "").strip().upper()
        raw_price = (row.get(normalized_headers["price"]) or "").strip()

        row_issues: list[str] = []
        if not name:
            row_issues.append("name cannot be empty")
        if not description:
            row_issues.append("description cannot be empty")
        else:
            word_count = len(description.split())
            if word_count > MAX_DESCRIPTION_WORDS:
                row_issues.append(
                    f"description must not exceed {MAX_DESCRIPTION_WORDS} words "
                    f"(got {word_count})"
                )
        if not category:
            row_issues.append("category cannot be empty")

        parsed_price: Decimal | None = None
        if not raw_price:
            row_issues.append("price cannot be empty")
        else:
            try:
                parsed_price = Decimal(raw_price)
                if not parsed_price.is_finite() or parsed_price <= 0:
                    row_issues.append("price must be greater than zero")
            except InvalidOperation:
                row_issues.append(f"invalid price '{raw_price}'")

        if row_issues:
            if len(row_errors) < MAX_REPORTED_ROW_ERRORS:
                row_errors.append(f"Row {row_num}: {'; '.join(row_issues)}")
            continue

        products.append(
            {
                "name": name,
                "description": description,
                "category": category,
                "price": str(parsed_price),
            }
        )

    if row_errors:
        suffix = (
            f" (showing first {MAX_REPORTED_ROW_ERRORS} errors)"
            if len(row_errors) == MAX_REPORTED_ROW_ERRORS
            else ""
        )
        raise BulkCsvValidationError(
            f"CSV row validation failed{suffix}:\n" + "\n".join(row_errors)
        )

    if not products:
        raise BulkCsvValidationError("Uploaded CSV contains no product rows.")

    return BulkCsvParseResult(
        products=products,
        extra_columns=extra_columns,
    )


def save_staged_bulk_upload(
    *,
    filename: str,
    user_id: str,
    conversation_id: str,
    parse_result: BulkCsvParseResult,
) -> StagedBulkUpload:
    upload_id = str(uuid.uuid4())
    record = {
        "upload_id": upload_id,
        "filename": filename,
        "user_id": user_id,
        "conversation_id": conversation_id,
        "created_at": time.time(),
        "count": len(parse_result.products),
        "extra_columns": parse_result.extra_columns,
        "products": parse_result.products,
    }
    _staged_file_path(upload_id).write_text(json.dumps(record), encoding="utf-8")

    return StagedBulkUpload(
        upload_id=upload_id,
        filename=filename,
        count=len(parse_result.products),
        extra_columns=parse_result.extra_columns,
        sample_products=parse_result.products[:3],
    )


def load_staged_bulk_upload(
    upload_id: str,
    user_id: str | None = None,
) -> dict[str, Any]:
    try:
        path = _staged_file_path(upload_id.strip())
    except ValueError as exc:
        raise ValueError("Invalid bulk upload ID.") from exc

    if not path.exists():
        raise FileNotFoundError(
            f"No staged bulk upload found for upload_id '{upload_id}'. "
            "It may have already been submitted or expired."
        )

    record = json.loads(path.read_text(encoding="utf-8"))

    created_at = record.get("created_at", 0)
    if time.time() - created_at > STAGED_UPLOAD_TTL_SECONDS:
        path.unlink(missing_ok=True)
        raise FileNotFoundError(
            f"Staged bulk upload '{upload_id}' has expired. Please upload the CSV again."
        )

    if user_id is not None and record.get("user_id") != user_id:
        raise PermissionError("You are not authorized to submit this bulk upload.")

    return record


def delete_staged_bulk_upload(upload_id: str) -> None:
    try:
        _staged_file_path(upload_id.strip()).unlink(missing_ok=True)
    except ValueError:
        pass


def format_staged_upload_context(staged: StagedBulkUpload) -> str:
    extra_note = (
        f" | Extra CSV columns ignored: {', '.join(staged.extra_columns)}"
        if staged.extra_columns
        else ""
    )
    sample_json = json.dumps(staged.sample_products, ensure_ascii=False)
    return (
        f"[BULK_UPLOAD_STAGED upload_id={staged.upload_id} "
        f"filename={staged.filename!r} valid_products={staged.count}"
        f"{extra_note} sample_products={sample_json}]"
    )
