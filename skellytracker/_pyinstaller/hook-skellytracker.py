"""The PyInstaller hook of skellytracker: data only. A commit that adds a data file type changes `includes`."""

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

datas = collect_data_files("skellytracker", includes=["**/*.yaml", "**/*.json"], excludes=["**/tests/**"])
datas += copy_metadata("skellytracker")  # the pipeline timing records the version of the package
hiddenimports = []
