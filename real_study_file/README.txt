What is in this folder, and what is not.

The paper's two delay models were built from the timing profile of a real study.
The profile belongs to the study's funder. It is not deposited and it is not in this package.

IN THIS FOLDER: seeds_and_start_hour.json
    Two things of the real study, published with permission: the start times of its six seeds,
    and the clock hour at which it began. The growing-model cells of the later simulators need
    these two things and nothing else. Every other number in the file is made up, so that the
    programs can start. The file says so itself.

NOT IN THIS FOLDER: delay_profile_v1_out.json
    The full timing profile. Every slowing-model cell needs it. If you hold it, put it here
    under that name. run_cell.py then runs every cell whose program is in the package.

run_cell.py never runs a slowing-model cell with the reduced file.
