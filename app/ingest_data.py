"""Run the offline, review-gated import of the supplied JSON datasets."""

import json

from app.services.data_ingestion import ingest_supplied_data


if __name__ == "__main__":
    print(json.dumps(ingest_supplied_data(), indent=2))
