import mne
import openneuro as on
import pyprep

import processing
from subject import DERIVATIVES_DIR, Cohort


def main() -> None:
    mne.set_log_level("warning")  # MNE prints a lot at its default level
    pyprep.setup_logging("info")  # pyprep reports which channels it flags and why
    # download_dataset()

    # cohort.tsv remembers each person's files (including ones the pipeline saved),
    # so a rerun can pick up where the last one stopped.
    if (DERIVATIVES_DIR / "cohort.tsv").exists():
        cohort = Cohort.load()
    else:
        cohort = Cohort.from_participants()
    subject = cohort.included()[0]

    if "epochs" in subject.files:  # cleaned on an earlier run: skip the slow part
        epochs = subject.load_epochs()
    else:
        trials = processing.match_trials(
            subject.load_table("events"), subject.load_table("log_1"), subject.load_table("log_2")
        )
        epochs, subject.qc = processing.clean(subject.load_raw(), trials, subject.load_montage())
        subject.save("epochs", epochs)
        cohort.save()
    print(epochs)

    evokeds = processing.average(epochs)
    print(evokeds)
    subject.save("evoked", evokeds)

    subject.erp_measures = processing.window_means(evokeds)
    print(subject.erp_measures)
    cohort.save()


# for subject in cohort.subjects:
#    try:
#       trials = processing.match_trials(subject.load("events"))
#            subject.save("trials", trials)
#            raw, montage = subject.load_raw(), subject.load_montage()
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
