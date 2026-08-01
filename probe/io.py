import csv


def append_csv_row(csv_path, columns, row):
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as output_file:
        writer = csv.writer(output_file)
        if write_header:
            writer.writerow(columns)
        writer.writerow(row)
