import json
import struct
import time
import zlib
import requests

from pathlib import Path
from tqdm import tqdm
from config import Config


# =========================================================
# DATASET CONFIGURATION
# =========================================================

INDEX_PATH = Path(__file__).parent / "dataset_index.json"

DATASET_DIR = Config.RAW_DATA_DIR / "LEVIR-MCI"

MAX_RETRIES = 3
TIMEOUT = 90


# =========================================================
# LOAD DATASET INDEX
# =========================================================

def load_dataset_index():

    with INDEX_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    return manifest["url"], manifest["index"]


# =========================================================
# CREATE DATASET DIRECTORIES
# =========================================================

def create_directories():

    for folder in ["A", "B", "label"]:

        directory = DATASET_DIR / folder

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# =========================================================
# DETERMINE OUTPUT FILE PATH
# =========================================================

def get_output_path(filename):

    if Path(filename).name != filename:
        raise ValueError("Invalid dataset filename")

    if filename.startswith("A_"):
        return DATASET_DIR / "A" / filename

    if filename.startswith("B_"):
        return DATASET_DIR / "B" / filename

    if filename.startswith("label_"):
        return DATASET_DIR / "label" / filename

    if filename.endswith(".json"):
        return DATASET_DIR / "captions.json"

    raise ValueError(f"Unknown file: {filename}")


# =========================================================
# CHECK FILE INTEGRITY
# =========================================================

def is_valid_file(filepath, expected_crc):

    if not filepath.is_file():
        return False

    data = filepath.read_bytes()

    return zlib.crc32(data) == expected_crc


# =========================================================
# DOWNLOAD SELECTED BYTES
# =========================================================

def download_range(url, start, end):

    headers = {
        "Range": f"bytes={start}-{end}",
        "Accept-Encoding": "identity"
    }

    expected_size = end - start + 1

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            with requests.get(
                url,
                headers=headers,
                timeout=TIMEOUT,
                stream=True
            ) as response:

                response.raise_for_status()

                if response.status_code != 206:
                    raise IOError(
                        "Server did not honour byte-range request."
                    )

                content_range = response.headers.get(
                    "Content-Range", ""
                )

                if not content_range.startswith(
                    f"bytes {start}-{end}/"
                ):
                    raise IOError("Unexpected content range.")

                data = response.raw.read(expected_size + 1)

                if len(data) != expected_size:
                    raise IOError("Incomplete download.")

                return data

        except (requests.RequestException, OSError) as error:

            print(
                f"\nAttempt {attempt}/{MAX_RETRIES} failed: "
                f"{error}"
            )

            if attempt == MAX_RETRIES:
                raise

            time.sleep(2 ** attempt)


# =========================================================
# EXTRACT INDIVIDUAL FILE
# =========================================================

def extract_file(buffer, entry, start):

    filename, offset, length, crc, method = entry

    position = offset - start

    if buffer[position:position + 4] != b"PK\x03\x04":
        raise ValueError(
            f"Invalid ZIP header: {filename}"
        )

    filename_length, extra_length = struct.unpack_from(
        "<HH",
        buffer,
        position + 26
    )

    position += 30 + filename_length + extra_length

    compressed_data = buffer[
        position:position + length
    ]

    if method == 8:

        raw_data = zlib.decompress(
            compressed_data,
            -15
        )

    elif method == 0:

        raw_data = compressed_data

    else:

        raise ValueError(
            f"Unsupported compression method: {method}"
        )

    if zlib.crc32(raw_data) != crc:
        raise ValueError(
            f"Checksum failed: {filename}"
        )

    return raw_data


# =========================================================
# DOWNLOAD A GROUP OF FILES
# =========================================================

def download_group(url, group, progress):

    pending = []

    for entry in group:

        filename, offset, length, crc, method = entry

        filepath = get_output_path(filename)

        if is_valid_file(filepath, crc):
            progress.update(1)
        else:
            pending.append(entry)

    if not pending:
        return

    start = min(item[1] for item in pending)

    end = max(
        item[1] + item[2] + 300
        for item in pending
    )

    buffer = download_range(url, start, end)

    for entry in pending:

        filename = entry[0]

        filepath = get_output_path(filename)

        raw_data = extract_file(
            buffer,
            entry,
            start
        )

        temporary_path = filepath.with_suffix(".part")

        temporary_path.write_bytes(raw_data)

        temporary_path.replace(filepath)

        progress.update(1)


# =========================================================
# DOWNLOAD DATASET SPLIT
# =========================================================

def download_split(url, index, split):

    groups = index[split]

    total_files = sum(
        len(group) for group in groups
    )

    print(f"\nDownloading {split.upper()} split")

    with tqdm(
        total=total_files,
        desc=split.upper(),
        unit="file"
    ) as progress:

        for group in groups:

            download_group(
                url,
                group,
                progress
            )


# =========================================================
# VERIFY DATASET
# =========================================================

def verify_dataset(index):

    print("\n" + "=" * 60)
    print("DATASET VERIFICATION")
    print("=" * 60)

    total_pairs = 0

    for split in ["train", "val", "test"]:

        groups = index[split]

        for group in groups:

            for entry in group:

                filename, _, _, crc, _ = entry

                filepath = get_output_path(filename)

                if not is_valid_file(filepath, crc):

                    raise ValueError(
                        f"Missing or corrupted: {filename}"
                    )

        pairs = len(groups[0])

        total_pairs += pairs

        print(f"{split.upper():10} : {pairs} pairs")

    print("-" * 60)
    print("Total image pairs:", total_pairs)
    print("Total image files:", total_pairs * 3)

    total_size = sum(
        file.stat().st_size
        for file in DATASET_DIR.rglob("*")
        if file.is_file()
    )

    print(
        "Dataset size:",
        round(total_size / (1024 ** 2), 2),
        "MB"
    )

    print("All indexed files verified successfully!")
    print("=" * 60)


# =========================================================
# MAIN FUNCTION
# =========================================================

def main():

    print("=" * 60)
    print("GEOREASON DATASET DOWNLOADER")
    print("=" * 60)

    Config.initialize_directories()

    create_directories()

    url, index = load_dataset_index()

    print("Dataset: LEVIR-MCI")
    print("Source: Hugging Face")
    print("Destination:", DATASET_DIR)

    for split in ["train", "val", "test"]:

        download_split(
            url,
            index,
            split
        )

    verify_dataset(index)

    print("\nDataset acquisition completed!")


if __name__ == "__main__":
    main()