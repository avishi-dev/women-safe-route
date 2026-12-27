from src.data.portal import download

URL = "https://data.cityofchicago.org/resource/4i42-qv3h.json"


def main(argv=None):
    download("cameras", URL, "chicago_cameras.csv", argv)


if __name__ == "__main__":
    main()
