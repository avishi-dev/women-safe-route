from src.data.portal import download

URL = "https://data.cityofchicago.org/resource/v6vf-nfxy.json"


def main(argv=None):
    download("lighting", URL, "chicago_lighting.csv", argv)


if __name__ == "__main__":
    main()
