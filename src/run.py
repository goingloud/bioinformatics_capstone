import mne
import openneuro as on
import pyprep

import processing
from subject import Cohort


def main() -> None:
    mne.set_log_level("warning")  # MNE prints a lot at its default level
    pyprep.setup_logging("info")  # pyprep reports which channels it flags and why
    # download_dataset()
    cohort = Cohort.from_participants()
    # print(cohort.subjects[0].load("events"))
    subject = cohort.included()[0]
    trials = processing.match_trials(
        subject.load_table("events"), subject.load_table("log_1"), subject.load_table("log_2")
    )
    print(trials)

    epochs, qc = processing.clean(subject.load("raw"), trials, subject.load_montage(), plot=True)
    print(epochs)
    print(qc)


# for subject in cohort.subjects:
#    try:
#       trials = processing.match_trials(subject.load("events"))
#            subject.save("trials", trials)
#            raw, montage = subject.load("raw"), subject.load_montage()
#            epochs, subject.qc = processing.clean(raw, trials, montage)
#            subject.save("epochs", epochs)
#            evoked = processing.average(epochs)
#            subject.save("evoked", evoked)
#    #            subject.erp_measures = processing.window_means(evoked)
#    except processing.Excluded as err:
#        subject.excluded = str(err)
# cohort.save()


#    cohort = cohort.load()
# analysis.statistics(cohort.included())
# analysis.figures(cohort.included())


def download_dataset() -> None:
    on.download(
        dataset="ds004796",
        target_dir="raw_data",
        include=[
            "participants.tsv",
            "task-msit_*.json",  # task-wide settings and event code key, shared by all subjects
            "sub-01/eeg/*task-msit*",  # one subject while testing
            "sourcedata/sub-01/",
        ],
    )


if __name__ == "__main__":
    main()
