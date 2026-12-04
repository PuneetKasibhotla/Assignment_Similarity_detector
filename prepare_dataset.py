"""Split the Clough-Stevenson short-answer corpus into same-question folders."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def split_dataset(archive_path, output_path):
    output = Path(output_path)
    with ZipFile(archive_path) as archive:
        members = archive.namelist()
        metadata_name = next(
            (name for name in members if PurePosixPath(name).name.casefold() == "file_information.csv"),
            None,
        )
        if metadata_name is None:
            raise ValueError("Could not find file_information.csv inside the dataset ZIP.")

        with archive.open(metadata_name) as metadata_file:
            rows = csv.DictReader(line.decode("utf-8-sig") for line in metadata_file)
            columns = {name.strip().casefold(): name for name in (rows.fieldnames or [])}
            if not {"file", "task", "category"} <= columns.keys():
                raise ValueError("Expected File, Task and Category columns in file_information.csv.")
            records = list(rows)

        text_members = {
            PurePosixPath(name).name.casefold(): name
            for name in members if PurePosixPath(name).suffix.casefold() == ".txt"
        }
        groups = defaultdict(list)
        missing = []
        for row in records:
            filename = Path(row[columns["file"]].strip()).name
            task = row[columns["task"]].strip().casefold()
            category = row[columns["category"]].strip().casefold()
            member = text_members.get(filename.casefold())
            if not member:
                missing.append(filename)
                continue
            if task and category:
                groups[task].append((category, filename, member))

        summary = []
        for task, submissions in sorted(groups.items()):
            task_folder = output / f"task_{task}"
            task_folder.mkdir(parents=True, exist_ok=True)
            labels_path = output / f"task_{task}_labels.csv"
            with labels_path.open("w", newline="", encoding="utf-8") as labels_file:
                writer = csv.writer(labels_file)
                writer.writerow(["uploaded_filename", "task", "category", "original_filename"])
                counts = Counter()
                for category, filename, member in submissions:
                    uploaded_name = f"{category}__{Path(filename).name}"
                    (task_folder / uploaded_name).write_bytes(archive.read(member))
                    writer.writerow([uploaded_name, task, category, filename])
                    counts[category] += 1
            summary.append((task, len(submissions), dict(sorted(counts.items()))))

    if not summary:
        raise ValueError("No task groups were found in file_information.csv.")
    return summary, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_zip", help="Path to the downloaded dataset ZIP")
    parser.add_argument("--output", default="prepared_tasks", help="Output folder (default: prepared_tasks)")
    args = parser.parse_args()

    summary, missing = split_dataset(args.dataset_zip, args.output)
    print(f"Created same-question submission folders in: {Path(args.output).resolve()}")
    for task, count, categories in summary:
        breakdown = ", ".join(f"{category}: {number}" for category, number in categories.items())
        print(f"task_{task}: {count} files ({breakdown})")
    if missing:
        print(f"Warning: {len(missing)} metadata entries had no matching TXT file.")


if __name__ == "__main__":
    main()
