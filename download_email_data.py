
import io
import zipfile
import urllib.request
from pathlib import Path

DATA_URL = (
    "https://github.com/MWiechmann/enron_spam_data/"
    "raw/master/enron_spam_data.zip"
)

DATA_FOLDER = Path("dataset")
DATA_FOLDER.mkdir(exist_ok=True)

OUTPUT_FILE = DATA_FOLDER / "enron_spam_data.csv"


def download_dataset():
    if OUTPUT_FILE.exists():
        print("Email dataset already exists!")
        print("Location:", OUTPUT_FILE)
        return

    print("Downloading Enron email dataset...")
    print("Please wait. The file may take a little time.")

    try:
        request = urllib.request.Request(
            DATA_URL,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(request, timeout=120) as response:
            zip_data = response.read()

        with zipfile.ZipFile(io.BytesIO(zip_data)) as archive:
            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if not csv_files:
                raise FileNotFoundError("CSV file not found inside ZIP.")

            csv_data = archive.read(csv_files[0])

        OUTPUT_FILE.write_bytes(csv_data)

        print("\nEmail dataset downloaded successfully!")
        print("Saved at:", OUTPUT_FILE)
        print("File size:", round(OUTPUT_FILE.stat().st_size / (1024 * 1024), 2), "MB")

    except Exception as error:
        print("\nDownload failed:", error)


if __name__ == "__main__":
    download_dataset()
