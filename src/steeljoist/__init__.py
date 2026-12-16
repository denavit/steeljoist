from .k_series import K_SERIES_DEPTHS, K_SERIES_DESIGNATIONS, K_SERIES_DESIGNATION_SET, is_standard_k_series_designation
from .parse_designations import parse_sji_joist_designation
from .bridging_rows import required_bridging_rows
from .members import Round, HotRolledDoubleAngle, HotRolledCrimpedAngle, ColdFormedAngle, ColdFormedDoubleAngle, ColdFormedChannel
from .joist import Joist
from .serialization import save_json, load_json

# Aliases for backward compatibility
JoistRound = Round
JoistDoubleAngle = HotRolledDoubleAngle
JoistCrimpedAngle = HotRolledCrimpedAngle
