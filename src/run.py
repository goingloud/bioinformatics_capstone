import openneuro as on

import processing
from subject import Cohort


def __main__() -> None:
    # download_dataset()
    cohort = Cohort.from_participants()
    # print(cohort.subjects[0].load("events"))
    subject = cohort.included()[0]
    trials = processing.match_trials(
        subject.load_table("events"), subject.load_table("log_1"), subject.load_table("log_2")
    )
    # for subject in cohort.subjects:
    #    try:
    #       trials = processing.match_trials(subject.load("events"))
    #            subject.save("trials", trials)
    #            epochs = processing.clean(subject.load("raw"), trials)
    #            subject.save("epochs", epochs)
    #            evoked = processing.average(epochs)
    #            subject.save("evoked", evoked)
    #    #            subject.erp_measures = processing.window_means(evoked)
    #    except Exception as err:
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
            "sourcedata/sub-01/logfiles/*task-msit_events*.txt",
        ],
    )


__main__()
