from PySDM.physics import si

OUT_DIR = "output_crossover"

# ---- baseline case ----------------------------------------------------------
# Shipway & Hill W2 case w, p0 (close to surface for warm clouds)
# E = 1 is PySDM's default for the geometric kernel (perfect collection) and is the upper bound

BASELINE = {
    "w": 2.0,  # [m/s] peak updraft speed
    "p0": 990.0,  # [hPa] surface pressure -> sets the air density profile
    "E": "1.0",  # collision efficiency: a number as a string
}

SWEEPS = {
    "w": [1.0, 2.0, 3.0],  # m/s
    # The initial potential temperature and vapor mixing ratio profiles are fixed
    # Changing p0 therefore also changes temperature, relative humidity and cloud base height, not
    # just the density -> use narrow range for p0
    # Also: PySDM's default terminal velocity (Gunn & Kinzer 1949) depends on
    # radius only, so air density does not enter the collision kernel through fall speed in this setup
    "p0": [970.0, 980.0, 990.0],  # hPa
    "E": ["0.25", "0.5", "1.0"],  # add "hydrodynamic" for Berry (1967) size-dependent E
}

FULL_NUMERICS = {
    "n_sd_per_gridbox": 128,
    "dt": 5 * si.s,
    "dz": 50 * si.m,
    "t_max": 60 * si.minutes,
}
QUICK_NUMERICS = {
    " n_sd_per_gridbox": 24,
    "dt": 10 * si.s,
    "dz": 100 * si.m,
    "t_max": 40 * si.minutes,
}
SAVE_EVERY = 60 * si.s  # how often super-droplet attributes are stored

# Fixed microphysical inputs (highly impactful)
N_CCN_STP = 50 / si.cm**3  # cloud condensation nuclei concentration at STP, RICO
KAPPA = 0.9  # aerosol hygroscopicity (same as PySDM notebook)

R_ACTIVATED = 1 * si.um  # CHOICE: particles larger than this count as "cloud droplets"
# (same lower bound PySDM uses for cloud water)
Z_MIN = 0 * si.m  # ignore the particle reservoir below z = 0 (inflow region)

# Operational crossover definition (see `crossover_from_model`).
#   1. "Typical collector" radius r_a(t): 99th number-percentile of cloud
#      droplets in the CONDENSATION-ONLY run.  (Collectors are the biggest
#      droplets of the population, and this is the analogue of curve (a).)
#   2. "Big-drop" radius r_b(t): mass-weighted 90th percentile radius
#      (90 % of liquid mass is in drops smaller than this).  Rain drops are
#      rare by number but dominate mass once collection starts, so a
#      mass-weighted statistic is the sensitive one.  Analogue of curve (b).
#   3. Onset time t*: first save time where r_b(collision run) exceeds
#      r_b(condensation-only run) by more than DEPARTURE_FACTOR.
#   4. Crossover radius r_x = r_a(t*)   <- the radius condensation has brought
#      droplets to when collection takes over (dotted lines in Fig. 6.15).
#   CAVEAT found in testing: in the warm1 case the updraft stops at t = 600 s,
#   so condensation growth stops too and r_a(t) goes flat after ~10 min.  Any
#   onset t* later than that gives the same r_x.  Example: changing E mostly
#   shifts t*, not r_x.  Report t* alongside r_x (both go in the summary CSV).
#   Alternatives worth trying: a rate-based definition (the radius at which
#   d r_b/dt in the collision run first exceeds the condensation d r_a/dt), or
#   a longer/steady updraft so that condensation keeps going.
DEPARTURE_FACTOR = 1.25

# Constants for the analytic estimate (Wallace & Hobbs Ch. 6)
RHO_L = 1000.0  # liquid water density [kg m^-3]
D_VAP = (
    2.4e-5  # diffusion coefficient of vapor in air [m^2 s^-1] (~ 5-10 C, 850-900 hPa)
)
ETA_AIR = 1.8e-5  # dynamic viscosity of air [kg m^-1 s^-1]
G_ACC = 9.81  # [m s^-2]
