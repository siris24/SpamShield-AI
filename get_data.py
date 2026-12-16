
import io
import zipfile
import urllib.request
from pathlib import Path

# Official UCI dataset URL
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

# Create dataset folder
DATA_FOLDER = Path("dataset")
DATA_FOLDER.mkdir(exist_ok=True)

# Dataset file path
DATA_FILE = DATA_FOLDER / "SMSSpamCollection"


def download_dataset():

    if DATA_FILE.exists():
        print("Dataset already exists!")
        return

    print("Downloading dataset... Please wait.")

    try:
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            zip_data = response.read()

        with zipfile.ZipFile(io.BytesIO(zip_data)) as archive:
            file_data = archive.read("SMSSpamCollection")

        DATA_FILE.write_bytes(file_data)

        print("Dataset downloaded successfully!")
        print("File saved at:", DATA_FILE)

    except Exception as error:
        print("Download failed:", error)


if __name__ == "__main__":
    download_dataset()
