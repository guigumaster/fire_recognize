"""
下载火灾监测数据集
数据来源：
- DB1: https://nextcloud.ig.umons.ac.be/s/nASDCFgsApgz8iB/download/FIRE_DATABASE_1.zip
- DB2: https://nextcloud.ig.umons.ac.be/s/pB94TdAMJrr7JtQ/download/FIRE_DATABASE_2.zip
- DB3: https://nextcloud.ig.umons.ac.be/s/GALdsKZfqDf9TyD/download/FIRE_DATABASE_3.zip
- Test: https://nextcloud.ig.umons.ac.be/s/GTf7wcpCFraPzxB/download/test.zip
- TestData: https://nextcloud.ig.umons.ac.be/s/py2DDt6mscBgFAE/download/TestData.zip
"""

import os
import urllib.request
import zipfile
from pathlib import Path


def download_file(url: str, output_path: str, chunk_size: int = 8192) -> None:
    """下载文件并显示进度"""
    print(f"Downloading {url}...")

    def reporthook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        if percent > 100:
            percent = 100
        print(f"\rProgress: {percent}%", end="")

    urllib.request.urlretrieve(url, output_path, reporthook)
    print(f"\nDownloaded to {output_path}")


def extract_zip(zip_path: str, extract_to: str) -> None:
    """解压zip文件"""
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")


def main():
    # 创建数据目录
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    # 数据集URL
    datasets = {
        "FIRE_DATABASE_1": "https://nextcloud.ig.umons.ac.be/s/nASDCFgsApgz8iB/download/FIRE_DATABASE_1.zip",
        "FIRE_DATABASE_2": "https://nextcloud.ig.umons.ac.be/s/pB94TdAMJrr7JtQ/download/FIRE_DATABASE_2.zip",
        "FIRE_DATABASE_3": "https://nextcloud.ig.umons.ac.be/s/GALdsKZfqDf9TyD/download/FIRE_DATABASE_3.zip",
        "test": "https://nextcloud.ig.umons.ac.be/s/GTf7wcpCFraPzxB/download/test.zip",
        "TestData": "https://nextcloud.ig.umons.ac.be/s/py2DDt6mscBgFAE/download/TestData.zip",
    }

    for name, url in datasets.items():
        zip_path = data_dir / f"{name}.zip"
        extract_path = data_dir / name

        # 下载
        if not zip_path.exists():
            try:
                download_file(url, str(zip_path))
            except Exception as e:
                print(f"Error downloading {name}: {e}")
                continue
        else:
            print(f"{zip_path} already exists, skipping download")

        # 解压
        if not extract_path.exists():
            try:
                extract_zip(str(zip_path), str(extract_path))
            except Exception as e:
                print(f"Error extracting {name}: {e}")
        else:
            print(f"{extract_path} already exists, skipping extraction")

    print("\nData download complete!")


if __name__ == "__main__":
    main()
