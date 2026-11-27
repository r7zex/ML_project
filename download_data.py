from hashlib import md5
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://zenodo.org/records/17985618/files/SendGuard900K.csv?download=1"
EXPECTED_MD5 = "0aac2132a8fbf876b4a305de4652e95a"
OUTPUT = Path(__file__).resolve().parent / "data" / "raw" / "SendGuard900K.csv"


def file_md5(path, chunk_size=8 * 1024 * 1024):
    checksum = md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT.exists():
        print(f"Файл уже существует: {OUTPUT}")
        return

    print("Скачиваю SendGuard900K.csv с Zenodo...")
    urlretrieve(URL, OUTPUT)

    checksum = file_md5(OUTPUT)
    if checksum != EXPECTED_MD5:
        OUTPUT.unlink(missing_ok=True)
        raise ValueError(
            f"MD5 не совпал: ожидался {EXPECTED_MD5}, получен {checksum}"
        )

    print(f"Готово: {OUTPUT}")


if __name__ == "__main__":
    main()
