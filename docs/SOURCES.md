# Sample corpus sources

Six short OSHA publications (U.S. Department of Labor). Works of the U.S. federal government are not
subject to copyright in the United States (17 U.S.C. § 105), so they are redistributed here unchanged
for demo and evaluation purposes. They are informational fact sheets, not legal advice; check
[osha.gov](https://www.osha.gov) for current guidance. `python scripts/fetch_docs.py` re-downloads them and
verifies the checksums recorded in that script.

| File in docs/ | Title | Source URL |
|---|---|---|
| lockout-tagout.pdf | Lockout/Tagout fact sheet (FS-3529, 12/2022) | https://www.osha.gov/sites/default/files/publications/OSHAFS3529.pdf |
| confined-space-atmospheric-testing.pdf | Procedures for Atmospheric Testing in Confined Spaces (9/2005) | https://www.osha.gov/sites/default/files/publications/ATMOSPHERIC_TEST_CONFINED.pdf |
| permit-required-confined-spaces.pdf | Permit-Required Confined Spaces QuickCard (OSHA 3214) | https://www.osha.gov/sites/default/files/publications/confined_space_permit.pdf |
| hydrogen-sulfide.pdf | Hydrogen Sulfide (H2S) fact sheet (10/2005) | https://www.osha.gov/sites/default/files/publications/HYDROGEN_SULFIDE_FACT.pdf |
| carbon-monoxide.pdf | Carbon Monoxide Poisoning fact sheet (FS-3522, 04/2012) | https://www.osha.gov/sites/default/files/publications/CARBONMONOXIDE-FACTSHEET.pdf |
| amputations.pdf | Amputations fact sheet (FS-3508, 04/2012) | https://www.osha.gov/sites/default/files/publications/AMPUTATION-FACTSHEET.pdf |

The BEIR SciFact benchmark used in the report is downloaded at bench time from
https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip (checksum in configs/bench.yaml)
and is not redistributed here.
