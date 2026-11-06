import openneuro as on

from subject import Cohort


def __main__():
    # download_dataset()
    Cohort.from_participants()


def download_dataset():
    on.download(
        dataset="ds004796",
        target_dir="raw_data",
        include=[
            "participants.tsv",
            "task-msit_*.json",  # task-wide settings and event code key, shared by all subjects
            "sub-01/eeg/*task-msit*",  # one subject while testing
        ],
    )


__main__()
