# Relativity and the clock of a Galileo satellite

Group G6C, Numerical Science IF.1204 (ISEP)

A clock in orbit does not tick at the same rate as a clock on the ground:

- **Gravity (general relativity):** gravity is weaker up there, so the clock runs **faster**.
- **Speed (special relativity):** the satellite moves fast, so the clock runs **slower**.

This code computes the total effect for the satellite **GSAT0201 (E18)**, which has an unusually elongated orbit, and shows what happens to GPS-style positioning if nobody corrects it.

**Main result:** the clock gains about **39.7 µs per day**, which is about **11.9 km of error per day on each measured distance**.

## Run it

You need Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python clock_sim.py             # figures 1 to 5
python corrections.py           # figures 6 to 8
python nav_fix.py               # figure 9
python real_orbit.py            # figure 10 (downloads about 10 MB the first time)
```

Each script takes a few seconds. Graphs go to `figures/`, numbers go to `results/`. Keep the four scripts in the same folder, because the last three import `clock_sim.py`.

## Where does the data come from?

**Figures 1 to 9 are simulated.** There is no measurement in them. We start from a few known values (size and shape of the orbit, mass of the Earth, speed of light) and compute the rest.

**Figure 10 uses real data:** the orbit and clock of GSAT0201 on 6 to 8 May 2018, published by ESA.

The simulation has 4 steps:

1. **Choose the times:** one point every 10 seconds, for 10 days.
2. **Find the orbit:** Kepler's laws give the distance `r` and the speed `v` of the satellite at each time.
3. **Compute the clock rate** at each time, compared with a clock at sea level:

   $$\text{rate} = \frac{1}{c^2}\left(W_0 - \frac{GM}{r} - \frac{v^2}{2}\right)$$

   `GM/r` is the gravity part, `v²/2` is the speed part, and `W0` is the reference value for a clock at sea level. A positive rate means the satellite clock runs fast.
4. **Add up the rates** over time (trapezoid rule). This gives the clock offset, in µs. Multiply by `c` to get the distance error.

## The four scripts

### 1. `clock_sim.py`: the main model

Does the 4 steps above for GPS, a normal Galileo satellite and GSAT0201. The other scripts reuse its functions.

| Function | What it does |
|---|---|
| `kepler_orbit` | distance and speed of the satellite at each time |
| `rate_parts` | gravity part and speed part of the clock rate |
| `cumtrap` | adds up the rates to get the clock offset |
| `run_scenario` | runs everything for one satellite and compares with the exact formula |
| `j2_check` | same calculation with a flattened Earth (called "J2") |

**Figure 1. Offset over one day.** Top: both clocks gain about 40 µs. Bottom: we remove the steady drift of GSAT0201, and a wave of ±381 ns is left. It exists because the orbit is not a circle, so distance and speed keep changing.

![Figure 1](figures/fig1_offset_1day.png)

**Figure 2. Offset over ten days**, for the three orbits.

![Figure 2](figures/fig2_offset_10days.png)

**Figure 3. Gravity and speed separately.** Gravity gives +46.4 µs per day, speed gives −6.7. Gravity wins.

![Figure 3](figures/fig3_sr_gr_1day.png)

**Figure 4. Distance error.** Offset of figure 2 multiplied by the speed of light.

![Figure 4](figures/fig4_range_error.png)

**Figure 5. Is a round Earth good enough?** Difference between a flattened Earth and a round one: about 1 ns after 3 days, so yes.

![Figure 5](figures/fig5_j2_sensitivity.png)

### 2. `corrections.py`: the corrections

**Figure 6. Removing the wave.** Top: the wave from our simulation and the formula used by real receivers, `F e √A sin E`, are on top of each other. Bottom: what is left after the correction, less than 0.1 ns (about 2 cm).

![Figure 6](figures/fig6_ecc_correction.png)

**Figure 7. Drift against altitude.** Same rate formula, for circular orbits from 200 km up to about 38,600 km. Low satellites (ISS) run slow, high ones run fast. The two effects cancel at about 3,170 km.

![Figure 7](figures/fig7_drift_vs_altitude.png)

**Figure 8. Is the time step small enough?** We repeat the simulation with steps from 1 s to 900 s and compare with the exact formula. With our 10 s step the error is under 0.0001 ns.

![Figure 8](figures/fig8_step_size.png)

The script also computes the GPS factory frequency, the effect of the latitude of the ground clock, and the Sagnac effect (the Earth turns while the signal travels). These are in `results/corrections_summary.txt`.

### 3. `nav_fix.py`: the effect on the position

We place a receiver in Paris and 24 Galileo satellites around the Earth. Every 5 minutes for one day, we add a clock error to the distances and let the receiver compute its position (least squares). The position error is the distance to the true point.

| Case | Mean position error |
|---|---|
| A. All satellites have the same drift | 0 m |
| B. GSAT0201 is used too, with its own drift | 176 m |
| C. Only the wave of GSAT0201 is not corrected | 41 m |
| D. The Sagnac effect is ignored | 26 m |

**Important:** in case A the position is still correct. When all the clocks are wrong by the same amount, the receiver thinks its own clock is wrong. So "12 km per day" is an error on each **distance**, not on the position.

**Figure 9. Position error over the day.** B and C have gaps because GSAT0201 is only visible from Paris 26 % of the time. Case A is not drawn because it is zero.

![Figure 9](figures/fig9_position_fix.png)

### 4. `real_orbit.py`: check with real data

Downloads the ESA files into `data/`, reads the lines of satellite E18, and puts the real orbit in our model instead of the Kepler orbit.

**Figure 10.** Top: the wave from the real orbit (388 ns) and from our model (381 ns) almost overlap. Bottom: the real clock. ESA had already removed the wave (grey), and what is left (red) is under 1 ns.

![Figure 10](figures/fig10_real_data.png)

The real clock cannot be used to check the 39.7 µs per day, because Galileo clocks are kept close to the system time. Only the wave can be checked.

## How do we know it is right?

| Check | We get | Expected |
|---|---|---|
| GPS drift | 38.6 µs/day | about 38 (course) |
| GPS factory frequency | 10 229 999.99543 Hz | 10 229 999.99543 Hz (GPS documentation) |
| Galileo rate | 4.7218 × 10⁻¹⁰ | 4.7219 × 10⁻¹⁰ (Mudrak et al., 2015) |
| GSAT0201 drift with the real orbit | 39.670 µs/day | 39.670 (our model) |

## Limits

- The clocks are perfect: no noise and no ageing.
- In `nav_fix.py` there is no atmosphere and the date is not a real one, so the results are orders of magnitude.

## Sources

- Orbit of GSAT0201 and nominal Galileo orbit: [European GNSS Service Centre](https://www.gsc-europa.eu/system-service-status/orbital-and-technical-parameters)
- GPS orbit: [ESA Navipedia](https://gssc.esa.int/navipedia/index.php/GPS_Space_Segment)
- Earth constants: WGS84 and [IERS Conventions 2010](https://iers.org/fileadmin/SharedDocs/Publikationen/EN/IERS/Publications/tn/TechnNote36/tn36.pdf)
- Real orbit and clock: [ESA/ESOC final products, GPS week 2000](http://navigation-office.esa.int/products/gnss-products/2000/)
- Galileo rate: [Mudrak et al., 2015](https://link.springer.com/article/10.1007/BF03404697)
