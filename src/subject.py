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

import mne
import pandas as pd
from mne_bids import BIDSPath, get_bids_path_from_fname, read_raw_bids

# Settings. Paths are relative, so run the pipeline from the project root.
BIDS_DIR = Path("raw_data")
TASK = "msit"
DERIVATIVES_DIR = BIDS_DIR / "derivatives" / "msit_pipeline"

# Everything Subject.save() can write and Subject.load() can return.
Data = mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked | list[mne.Evoked] | pd.DataFrame


@dataclass
class Subject:
    """One participant: who they are, their small results, and where their files are."""

    sub_id: str  # BIDS label, e.g. "sub-01"
    age: int  # years
    sex: int  # 0 = male, 1 = female
    apoe_e4: int  # number of APOE e4 alleles (0, 1 or 2), the Alzheimer's risk variant

    erp_measures: dict = field(default_factory=dict)  # measure name -> mean voltage in its window
    # Why this person was ruled out; None means not ruled out so far. Everyone starts
    # included, and the first screening or processing step they fail records its reason here.
    excluded: str | None = None

    # Name -> path for every file this person has, original or derived.
    # Use save() and load() rather than reading or writing these paths directly.
    files: dict[str, Path] = field(default_factory=dict)

    def save(self, name: str, obj: Data) -> Path:
        """Write a result to this person's derivatives folder and record it as files[name].

        The file type follows the object: a DataFrame becomes <sub_id>_<name>.tsv, and
        MNE Raw, Epochs or Evoked become <sub_id>_<name>-raw.fif, -epo.fif or -ave.fif.
        Saving under a name that already exists overwrites it, except for original data
        (anything outside DERIVATIVES_DIR), which raises ValueError.

        Returns the path written.
        """
        if name in self.files and not self.files[name].is_relative_to(DERIVATIVES_DIR):
            raise ValueError(
                f"'{name}' is original data at {self.files[name]}; save under a new name"
            )

        sub_dir = DERIVATIVES_DIR / self.sub_id
        sub_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.sub_id}_{name}"

        # The -raw/-epo/-ave endings are MNE's naming convention; load() relies on them.
        if isinstance(obj, pd.DataFrame):
            path = sub_dir / f"{stem}.tsv"
            obj.to_csv(path, sep="\t", index=False)
        elif isinstance(obj, mne.io.BaseRaw):
            path = sub_dir / f"{stem}-raw.fif"
            obj.save(path, overwrite=True)
        elif isinstance(obj, mne.BaseEpochs):
            path = sub_dir / f"{stem}-epo.fif"
            obj.save(path, overwrite=True)
        elif isinstance(obj, mne.Evoked | list):
            path = sub_dir / f"{stem}-ave.fif"
            mne.write_evokeds(path, obj, overwrite=True)
        else:
            raise TypeError(f"can't save {type(obj).__name__}")

        self.files[name] = path
        return path

    def load(self, name: str) -> Data:
        """Read the file recorded as files[name], fully loaded into memory.

        "raw" is the original recording, read through mne-bids so channel and event
        information from the dataset is attached. "events" is the dataset's events table.
        An Evoked file saved from a list comes back as a list, unless it holds only one
        condition, in which case it comes back as a single Evoked.
        """
        path = self.files[name]
        if path.suffix == ".vhdr":
            return read_raw_bids(get_bids_path_from_fname(path), verbose=False).load_data()
        if path.suffix == ".tsv":
            return pd.read_csv(path, sep="\t")
        if path.name.endswith("-raw.fif"):
            return mne.io.read_raw_fif(path, preload=True)
        if path.name.endswith("-epo.fif"):
            return mne.read_epochs(path, preload=True)
        if path.name.endswith("-ave.fif"):
            # MNE declares this returns either a list or a single Evoked, so handle both.
            evokeds = mne.read_evokeds(path)
            if isinstance(evokeds, list) and len(evokeds) == 1:
                return evokeds[0]
            return evokeds
        raise ValueError(f"don't know how to read {path}")


@dataclass
class Cohort:
    """Every participant in the study, saved to and loaded from cohort.tsv."""

    subjects: list[Subject] = field(default_factory=list)

    @classmethod
    def from_participants(cls, bids_dir: Path = BIDS_DIR) -> "Cohort":
        """Build a Subject for each person who did the EEG session.

        Reads participants.tsv and points each Subject at their original recording
        ("raw") and events table ("events"). This is the first screening step: anyone
        whose recording is missing is excluded with "no MSIT recording". Excluded people
        are marked, not dropped, so everyone still appears in cohort.tsv with their reason.
        """
        df = pd.read_csv(
            bids_dir / "participants.tsv",
            sep="\t",
            usecols=["participant_id", "age", "sex", "APOE_haplotype", "second_phase"],
        )
        df = df[df["second_phase"] == 1]  # the EEG session was the study's second phase

        subjects = []
        for row in df.to_dict("records"):
            sub_id = row["participant_id"]
            raw = BIDSPath(
                root=bids_dir,
                subject=sub_id.removeprefix("sub-"),
                task=TASK,
                datatype="eeg",
                suffix="eeg",
                extension=".vhdr",
            )
            events = raw.copy().update(suffix="events", extension=".tsv")
            subjects.append(
                Subject(
                    sub_id=sub_id,
                    age=int(row["age"]),
                    sex=int(row["sex"]),
                    apoe_e4=row["APOE_haplotype"].count("e4"),  # stored as e.g. "e3/e4"
                    files={"raw": raw.fpath, "events": events.fpath},
                    excluded=None if raw.fpath.exists() else "no MSIT recording",
                )
            )
        return cls(subjects)

    def included(self) -> list[Subject]:
        """The subjects not ruled out so far. Shrinks as each step excludes people.

        Loop over this in every step, so people already excluded are skipped.
        """
        return [s for s in self.subjects if s.excluded is None]

    def save(self, path: Path = DERIVATIVES_DIR / "cohort.tsv") -> Path:
        """Write one row per subject to a TSV and return its path.

        Columns are the subject's fields, then one erp_<name> column per ERP measure and
        one file_<name> column per recorded file. Subjects missing a measure or file get
        an empty cell. The EEG files themselves aren't touched; only their paths are written.
        """
        rows = []
        for s in self.subjects:
            row = {
                "sub_id": s.sub_id,
                "age": s.age,
                "sex": s.sex,
                "apoe_e4": s.apoe_e4,
                "excluded": s.excluded,
            }
            row |= {f"erp_{k}": v for k, v in s.erp_measures.items()}
            row |= {f"file_{k}": v for k, v in s.files.items()}
            rows.append(row)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
        return path

    @classmethod
    def load(cls, path: Path = DERIVATIVES_DIR / "cohort.tsv") -> "Cohort":
        """Rebuild a Cohort from a TSV written by save(), without loading any EEG."""
        df = pd.read_csv(path, sep="\t")
        subjects = []
        for row in df.to_dict("records"):
            # Empty cells read back as NaN; drop them so a missing measure or file stays missing.
            present = {k: v for k, v in row.items() if pd.notna(v)}
            subjects.append(
                Subject(
                    sub_id=str(present["sub_id"]),
                    age=int(present["age"]),
                    sex=int(present["sex"]),
                    apoe_e4=int(present["apoe_e4"]),
                    excluded=present.get("excluded"),
                    # str(k) keeps Pylance happy: pandas types column names as Hashable.
                    erp_measures={
                        str(k).removeprefix("erp_"): v
                        for k, v in present.items()
                        if str(k).startswith("erp_")
                    },
                    files={
                        str(k).removeprefix("file_"): Path(v)
                        for k, v in present.items()
                        if str(k).startswith("file_")
                    },
                )
            )
        return cls(subjects)
