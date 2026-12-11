"""Data model for the MSIT pipeline: one Subject per person,
gathered into a Cohort(list of subjects).

A Subject knows
-what results exist for a person
-where they live on disk
-and how to save and load them.

Small results (ERP window means, exclusion reason) stay in memory;
large ones (trials, epochs, evoked) live in files, so only one person's EEG needs to be
in memory at a time.

This is supposed to be the only module that reads or writes files; processing.py
and analysis.py take data in and hand results back.

On disk, the original BIDS dataset is read but never changed, and outputs go to
derivatives/ (one folder per person) with a cohort.tsv indexing everyone:

    raw_data/                           original BIDS dataset (read only)
        participants.tsv
        sub-01/eeg/sub-01_task-msit_eeg.vhdr
        derivatives/msit_pipeline/
            cohort.tsv                  one row per person
            sub-01/
                sub-01_trials.tsv
                sub-01_epochs-epo.fif
                sub-01_evoked-ave.fif
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import mne
import openneuro
import pandas as pd
from mne_bids import get_bids_path_from_fname, read_raw_bids

# Settings. Paths are relative, so run the pipeline from the project root.
BIDS_DIR = Path("raw_data")
DATASET = "ds004796"  # PEARL-Neuro on OpenNeuro
TASK = "msit"
DERIVATIVES_DIR = BIDS_DIR / "derivatives" / "msit_pipeline"

# Every kind of data Subject.save() can write and Subject.load() can return.
SavedData = pd.DataFrame | mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked | list[mne.Evoked]


@dataclass
class Subject:
    """One participant: who they are, their small results, and where their files are."""

    sub_id: str  # BIDS label, e.g. "sub-01"
    age: int  # years
    sex: int  # 0 = male, 1 = female
    apoe_e4: int  # number of APOE e4 alleles (0, 1 or 2), the Alzheimer's risk variant

    # Why this person was ruled out; None means not ruled out so far. Everyone starts
    # included, and the first screening or processing step they fail records its reason here.
    excluded: str | None = None

    # field(default_factory=dict) gives each Subject its own new empty dict.
    # (Writing "= {}" would make every Subject share one dict.)
    erp_measures: dict[str, float] = field(default_factory=dict)  # measure name -> mean voltage
    qc: dict[str, int] = field(default_factory=dict)  # cleaning counts, e.g. n_bad_channels
    files: dict[str, Path] = field(default_factory=dict)  # name -> path; use save() and load()

    def save(self, name: str, obj: SavedData) -> Path:
        """Write a result to this person's derivatives folder and record it as files[name].

        obj can be a pandas DataFrame (saved as .tsv), or an MNE Raw, Epochs, Evoked,
        or list of Evoked (saved as .fif). Saving under a name that already exists
        overwrites it, except for original data, which raises ValueError.

        Returns the path written.
        """
        # Original data lives outside the derivatives folder and must never be overwritten.
        if name in self.files:
            old_path = self.files[name]
            if not old_path.is_relative_to(DERIVATIVES_DIR):
                raise ValueError(f"'{name}' is original data at {old_path}; use a new name")

        folder = DERIVATIVES_DIR / self.sub_id
        folder.mkdir(parents=True, exist_ok=True)
        start = f"{self.sub_id}_{name}"  # e.g. "sub-01_epochs"

        # The -raw/-epo/-ave endings are MNE's naming convention; load() relies on them.
        if isinstance(obj, pd.DataFrame):
            path = folder / f"{start}.tsv"
            obj.to_csv(path, sep="\t", index=False)
        elif isinstance(obj, mne.io.BaseRaw):
            path = folder / f"{start}-raw.fif"
            obj.save(path, overwrite=True)
        elif isinstance(obj, mne.BaseEpochs):
            path = folder / f"{start}-epo.fif"
            obj.save(path, overwrite=True)
        elif isinstance(obj, mne.Evoked) or isinstance(obj, list):
            path = folder / f"{start}-ave.fif"
            mne.write_evokeds(path, obj, overwrite=True)
        else:
            raise TypeError(f"can't save a {type(obj).__name__}")

        self.files[name] = path
        return path

    def load(self, name: str) -> SavedData | mne.channels.DigMontage:
        """Read the file recorded as files[name] and return it.

        "raw" is the original recording, read through mne-bids so the dataset's channel
        and event information is attached. "events" is the dataset's events table.
        "coords" is the person's scanned electrode positions, as an MNE montage.
        An Evoked file holding one condition comes back as a single Evoked;
        one holding several comes back as a list.
        """
        path = self.files[name]

        if path.suffix == ".vhdr":
            bids_path = get_bids_path_from_fname(path)
            raw: mne.io.BaseRaw = read_raw_bids(bids_path, verbose=False)
            raw.load_data()
            return raw

        if path.suffix == ".tsv":
            return pd.read_csv(path, sep="\t")

        if path.suffix == ".txt":
            return read_task_log(path)

        if path.suffix == ".sfp":
            return read_scanned_montage(path)

        if path.name.endswith("-raw.fif"):
            return mne.io.read_raw_fif(path, preload=True)

        if path.name.endswith("-epo.fif"):
            return mne.read_epochs(path, preload=True)

        if path.name.endswith("-ave.fif"):
            evokeds = mne.read_evokeds(path)
            # MNE may hand back a list or a single Evoked, so check before indexing.
            if isinstance(evokeds, list) and len(evokeds) == 1:
                return evokeds[0]
            return evokeds

        raise ValueError(f"don't know how to read {path}")

    def load_table(self, name: str) -> pd.DataFrame:
        """Like load(), but promises a table, so type checkers know what comes back."""
        data = self.load(name)
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"'{name}' is a {type(data).__name__}, not a table")
        return data

    def load_raw(self) -> mne.io.BaseRaw:
        """Like load("raw"), but promises a recording, so type checkers know what comes back."""
        raw = self.load("raw")
        if not isinstance(raw, mne.io.BaseRaw):
            raise TypeError(f"'raw' is a {type(raw).__name__}, not a recording")
        return raw

    def load_epochs(self) -> mne.BaseEpochs:
        """Like load("epochs"), but promises epochs, so type checkers know what comes back."""
        epochs = self.load("epochs")
        if not isinstance(epochs, mne.BaseEpochs):
            raise TypeError(f"'epochs' is a {type(epochs).__name__}, not epochs")
        return epochs

    def load_montage(self) -> mne.channels.DigMontage:
        """This person's scanned electrode positions (including FCz, the reference)."""
        montage = self.load("coords")
        if not isinstance(montage, mne.channels.DigMontage):
            raise TypeError(f"'coords' is a {type(montage).__name__}, not a montage")
        return montage


def read_scanned_montage(path: Path) -> mne.channels.DigMontage:
    """Read one person's scanned electrode positions (CapTrak .sfp), centred on the head.

    The scanner's axes already point the way MNE expects (x right ear, y nose, z up),
    but its origin sits about 4 cm below the centre of the head, and the file has no
    nose/ear landmarks for MNE to fix that with. MNE treats (0, 0, 0) as the head's
    centre when projecting electrodes onto scalp maps (and pyprep's channel checks
    assume the same), so an off-centre origin squashes every electrode toward the
    middle. Fitting a sphere to the electrodes and moving its centre to (0, 0, 0)
    puts them back where they belong.
    """
    montage = mne.channels.read_custom_montage(path, coord_frame="head")

    # Fit a sphere to the electrode positions to find the head's centre.
    info = mne.create_info(montage.ch_names, sfreq=1000.0, ch_types="eeg")
    info.set_montage(montage)
    _, centre, _ = mne.bem.fit_sphere_to_headshape(info, dig_kinds="eeg", units="m")

    positions = montage.get_positions()["ch_pos"]
    centred = {}
    for name, position in positions.items():
        centred[name] = position - centre
    return mne.channels.make_dig_montage(ch_pos=centred, coord_frame="head")


def read_task_log(path: Path) -> pd.DataFrame:
    """Read one block's task log (written by the Presentation software) as a table.

    The file is tab-separated despite ending in .txt. Only the three columns that line
    up on every row are kept:
        Event Type  "Picture" (a screen was shown) or "Response" (a button was pressed)
        Code        for a trial, the digits shown, with leading zeros lost ("20" is 020);
                    "INT" is the screen between trials and "break" a rest screen;
                    for a Response, the button pressed (1, 2 or 3)
        Time        tenths of a millisecond since the block started
    """
    log = pd.read_csv(
        path,
        sep="\t",
        skiprows=[1],  # the line under the header is just tabs
        usecols=["Event Type", "Code", "Time"],
        dtype={"Code": str},  # codes are text: "INT", "break", and digits whose zeros matter
    )
    log = log.dropna(subset=["Event Type"])  # the file ends with lines of empty tabs
    log["Time"] = log["Time"].astype(int)
    return log


@dataclass
class Cohort:
    """Every participant in the study, saved to and loaded from cohort.tsv."""

    subjects: list[Subject] = field(default_factory=list)

    # A classmethod is called on the class itself, e.g. Cohort.from_participants(),
    # and is used here to build a new Cohort. "cls" means the Cohort class, and the
    # return type "Self" means "an object of this class", i.e. a Cohort.
    @classmethod
    def from_participants(cls, bids_dir: Path = BIDS_DIR) -> Self:
        """Build a Subject for each person who did the EEG session.

        Points each Subject at their original files:
            "raw"     the EEG recording
            "events"  stimulus and response times on the EEG clock, with condition codes
            "log_1"   task log for block 1: digits shown and buttons pressed (for scoring)
            "log_2"   task log for block 2
            "coords"  electrode positions scanned at the session (CapTrak)
        This is the first screening step: anyone missing one of these files is excluded,
        with the missing file named as the reason. Excluded people are marked, not removed,
        so everyone still appears in cohort.tsv with their reason.
        """
        table = pd.read_csv(bids_dir / "participants.tsv", sep="\t")

        subjects: list[Subject] = []
        # to_dict("records") turns the table into a list of rows, each a dict of column -> value
        for row in table.to_dict("records"):
            if row["second_phase"] != 1:  # the EEG session was the study's second phase
                continue

            sub_id = row["participant_id"]
            subject = Subject(
                sub_id=sub_id,
                age=int(row["age"]),
                sex=int(row["sex"]),
                apoe_e4=row["APOE_haplotype"].count("e4"),  # stored as e.g. "e3/e4"
            )

            eeg_folder = bids_dir / sub_id / "eeg"
            subject.files["raw"] = eeg_folder / f"{sub_id}_task-{TASK}_eeg.vhdr"
            subject.files["events"] = eeg_folder / f"{sub_id}_task-{TASK}_events.tsv"

            log_folder = bids_dir / "sourcedata" / sub_id / "logfiles"
            subject.files["log_1"] = log_folder / f"{sub_id}_task-{TASK}_events_1.txt"
            subject.files["log_2"] = log_folder / f"{sub_id}_task-{TASK}_events_2.txt"
            coords_folder = bids_dir / "sourcedata" / sub_id / "coords"
            subject.files["coords"] = coords_folder / f"{sub_id}_coords.sfp"

            for name, path in subject.files.items():
                if not path.exists():
                    subject.excluded = f"missing {name} file"
                    break

            subjects.append(subject)

        return cls(subjects)

    def restore(self, saved: "Cohort") -> None:
        """Carry an earlier run's results over to the people still included.

        Who is included comes from this cohort (so people downloaded since are picked
        up); their saved files, QC counts and ERP measures come from saved. Saved files
        that no longer exist are dropped, so deleting one makes that step run again.
        """
        previous = {}  # sub_id -> that person's Subject from the earlier run
        for old in saved.subjects:
            previous[old.sub_id] = old

        for subject in self.included():
            if subject.sub_id not in previous:
                continue
            old = previous[subject.sub_id]
            for name, path in old.files.items():
                # Keep saved results that still exist; original files come from screening.
                if path.exists() and name not in subject.files:
                    subject.files[name] = path
            subject.qc = old.qc
            subject.erp_measures = old.erp_measures

    def included(self) -> list[Subject]:
        """The subjects not ruled out so far. Shrinks as each step excludes people.

        Loop over this in every step, so people already excluded are skipped.
        """
        kept: list[Subject] = []
        for subject in self.subjects:
            if subject.excluded is None:
                kept.append(subject)
        return kept

    def save(self, path: Path = DERIVATIVES_DIR / "cohort.tsv") -> Path:
        """Write one row per subject to a TSV and return its path.

        Columns are the subject's details, then one "erp_<name>" column per ERP measure,
        one "qc_<name>" column per cleaning count and one "file_<name>" column per file.
        A subject missing a measure or file gets an empty cell. Only file paths are
        written, not the EEG itself.
        """
        rows: list[dict[str, Any]] = []
        for subject in self.subjects:
            row: dict[str, Any] = {
                "sub_id": subject.sub_id,
                "age": subject.age,
                "sex": subject.sex,
                "apoe_e4": subject.apoe_e4,
                "excluded": subject.excluded,
            }
            for measure, value in subject.erp_measures.items():
                row["erp_" + measure] = value
            for count_name, count in subject.qc.items():
                row["qc_" + count_name] = count
            for file_name, file_path in subject.files.items():
                row["file_" + file_name] = file_path
            rows.append(row)

        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
        return path

    @classmethod
    def load(cls, path: Path = DERIVATIVES_DIR / "cohort.tsv") -> Self:
        """Rebuild a Cohort from a TSV written by save(). No EEG is loaded."""
        table = pd.read_csv(path, sep="\t")

        subjects: list[Subject] = []
        for row in table.to_dict("records"):
            subject = Subject(
                sub_id=row["sub_id"],
                age=int(row["age"]),
                sex=int(row["sex"]),
                apoe_e4=int(row["apoe_e4"]),
            )

            # Empty cells are read back as NaN ("not a number"), so treat them as missing.
            if not pd.isna(row["excluded"]):
                subject.excluded = row["excluded"]

            for column, value in row.items():
                column = str(column)  # column names are text; str() makes that clear to Pylance
                if pd.isna(value):
                    continue
                if column.startswith("erp_"):
                    measure = column[len("erp_") :]
                    subject.erp_measures[measure] = value
                elif column.startswith("qc_"):
                    count_name = column[len("qc_") :]
                    subject.qc[count_name] = int(value)  # read back as float if any cell is empty
                elif column.startswith("file_"):
                    file_name = column[len("file_") :]
                    subject.files[file_name] = Path(value)

            subjects.append(subject)

        return cls(subjects)


def download_participants(bids_dir: Path = BIDS_DIR) -> None:
    """Download the participants table from OpenNeuro, if it isn't on disk yet.

    Cohort.from_participants() reads it to know who is in the study, so on a fresh
    copy of the project this has to come first.
    """
    if (bids_dir / "participants.tsv").exists():
        return
    openneuro.download(
        dataset=DATASET,
        target_dir=bids_dir,
        include=["participants.tsv", "participants.json"],
    )


def download_subject(number: int, bids_dir: Path = BIDS_DIR) -> str:
    """Download one person's MSIT files from OpenNeuro and return their ID, e.g. 2 -> "sub-02".

    Gets the recording and events, the task logs and the scanned electrode positions,
    plus the dataset-wide files every person needs. Files already on disk are skipped.
    """
    sub_id = f"sub-{number:02d}"
    openneuro.download(
        dataset=DATASET,
        target_dir=bids_dir,
        include=[
            "participants.tsv",
            "participants.json",
            f"task-{TASK}_*.json",  # task settings and event code key, shared by everyone
            f"{sub_id}/eeg/*task-{TASK}*",
            f"sourcedata/{sub_id}",
        ],
    )
    return sub_id
