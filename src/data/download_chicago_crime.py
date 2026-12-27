from src.data.portal import download

URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.json"


def main(argv=None):
    download("crime", URL, "chicago_crime_2021_present.csv", argv)


if __name__ == "__main__":
    main()
