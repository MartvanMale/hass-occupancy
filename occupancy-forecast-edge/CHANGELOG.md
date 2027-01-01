## Unreleased

## 0.7.2 - 2027-01-01

### Changed

- **The libraries the add-on is built on are updated**: pandas to 3.1.2, numpy to 2.6.0, pyarrow to 27.0.0, scikit-learn to 1.10.0, fastapi to 0.170.8, uvicorn to 0.58.0, holidays to 0.111, paho-mqtt to 2.2.0 and websockets to 17.4. The pyarrow update fixes a security problem (CVE-2026-111497) in a feature the add-on does not use. The models saved by the previous version are not reused, so the add-on retrains on its first start after this update and publishes no forecast until that training finishes.

## 0.7.1 - 2026-10-28

### Fixed

- Training no longer runs the Home Assistant host out of memory. If there is not enough memory to train a model, the add-on log says so and forecasting continues with the models already in use.
- A training run that fails now says why in the add-on log.
- A training run that fails is retried the next day instead of at the next weekly run. If you restart the add-on before the retry, the retry is dropped and training waits for its next scheduled run.

## 0.7.0 - 2026-10-24

### Added

- The forecast now reads the next alarm on each person's phone, from the Home Assistant app's Next alarm sensor. Forecasts are a few percent more accurate from one to about six hours ahead, and the gain goes to whoever's alarm time varies from day to day, not to someone who wakes at the same time. The Next alarm sensor has to be enabled in the Home Assistant app on each person's phone for the forecast to use it.
- The forecast now also compares each hour with the same weekday over the last eight weeks, not only the last four, which makes it more accurate from about seven hours ahead.

## 0.6.0 - 2026-10-17

### Added

- The Setup tab has a Training schedule section where you choose the day, hour and minute of the scheduled training run.
- The panel now updates on its own. Times and countdowns stay current, and a new forecast or a finished training run appears as soon as it happens instead of at the next refresh.

### Changed

- Scheduled training now runs on Saturday at 03:23 by default, instead of Monday at 04:00. While the history is still short it runs daily at that time.
- Scheduled training starts at the chosen minute, instead of up to five minutes later. A changed training time applies as soon as you save it.

### Fixed

- Restarting the add-on shortly after a scheduled training run no longer starts a second one.

## 0.5.0 - 2026-10-15

### Added

- You can now run the add-on without Supervisor, on Home Assistant Container or Core, as a Docker image. It reads Home Assistant with a long-lived access token, publishes to your MQTT broker and serves its panel over HTTPS behind a password. [Running without Supervisor](https://github.com/MartvanMale/hass-occupancy/blob/main/docs/standalone.md) covers setup.

### Changed

- Updated pandas to 3.0.6, holidays to 0.105 and uvicorn to 0.54.0.

## 0.4.3 - 2026-10-13

### Fixed

- Training uses fewer processes when memory is short, so it no longer runs the Home Assistant host out of memory and stops the add-on. If there is not enough memory to train at all, or a training run is still cut short, the add-on keeps forecasting with its previous models and the add-on log says so.
- A training run that does not finish no longer leaves some forecast hours empty until the next successful run.

## 0.4.2 - 2026-09-14

### Fixed

- Training no longer fails with "window shape cannot be larger than input array shape". It failed with less than about seven weeks of history, after adding a person on the **Setup** tab, or when nobody in the household reports a distance to home.
- The add-on log names any signal with no values in the history, shows a failure that repeats across horizons once, and no longer ends a train with `pgrep` errors.

## 0.4.1 - 2026-09-13

### Changed

- The description of the **Admin users** option on the Configuration tab is shorter.

## 0.4.0 - 2026-09-13

### Added

- **A Connections tab.** Where history comes from, the MQTT broker and the Home Assistant event subscription each get a card, and each card now carries its own status: the broker card says whether it is connected, the history card how many days are archived. The Status card that used to collect all of that in one box on the Setup tab is gone — what is left of it appears only when something is wrong, as a notice at the top of Setup.
- **A "Check broker" button**, beside the broker settings. It connects under its own name so that testing cannot disturb the live connection, and reports what it found — including the host and port it tried.
- **The history source and the MQTT broker are now set on the Connections tab.** The add-on's Configuration tab could not hide the InfluxDB fields when you were not using InfluxDB, or the broker fields when Home Assistant's own broker was fine, so all twelve options were always on screen. Those ten now live on the add-on's own panel, where they only appear when they apply. **You do not need to do anything, and nothing you entered is lost**: your existing values are copied across the first time the add-on starts after this update, and each is then removed from the Configuration tab once the panel holds the same value. One that differs is left where it is and does nothing — set it on the Connections tab. If you go back to 0.3.x, enter the InfluxDB and broker settings again.
- **The Setup tab is shorter.** The person group, holiday calendar and night shading each had a card to themselves and now share one, "Optional signals"; the crossing cuts and the forecast record share another, "Tuning". "What the model will train on" now opens the tab rather than closing it, in two columns. Save stays in view at the bottom of the page rather than below everything, and says when there is something unsaved.
- **A "Check connection" button for InfluxDB.** It reports, in order, whether the server answers and which version it is, whether the token was accepted, whether the bucket exists — listing the ones it can see if it does not — and how many rows it found for your people in the last 24 hours. That last one is the useful one: it tells "wrong address" apart from "right address, no data". On InfluxDB 1.x it also spells out that the token is `username:password` and that the bucket is written `database/retention-policy`, such as `homeassistant/autogen`.
- **The Data tab's first two cards now work when history comes from InfluxDB.** "The archive" and "One entity, as the model reads it" used to say only that there was no local archive to inspect; they now read the bucket. They list the entities the add-on is configured to read rather than everything in the bucket, so an entity you configured but that has never reported still shows up as having no history. There is no "on disk" figure, because the bucket is shared with the rest of Home Assistant.

### Changed

- **The libraries the add-on is built on are updated**, among them pandas 3 and scikit-learn 1.9. Models saved by the previous version are set aside rather than loaded, so the first start after this update retrains straight away, and no forecast is published until that training finishes.
- **The Indian holiday calendar no longer flags regional festivals** such as Makar Sankranti and Pongal. The holidays library now lists them as optional. Republic Day and the other national holidays are unchanged.

### Fixed

- **InfluxDB 1.8 archives are readable.** Against a 1.8 server every query answered zero rows, so the add-on reported having no usable history at all while looking straight at a database full of it. 1.8 prefixes its responses with three lines that InfluxDB 2 leaves out, and those were being read as the column headings. Reported by Charles Kalko, who also wrote the fix.
- **The arrival ETA is never answered by a model saved under an older library version.** Such a model is ignored until training replaces it, instead of being loaded and trusted.

## 0.3.1 - 2026-09-12

### Changed

- **"Next expected change" is one sentence again.** It no longer appends how many of that weekday you went out on, or the spread around the hour, so the row reads "Expected to leave around 07:15 Monday." and stops there.
- The Setup tab says less. Several cards carried a second sentence explaining themselves; those are shortened or gone. Nothing you can set has changed.

## 0.3.0 - 2026-09-12

### Added

- **How long the forecast record is kept is now a setting**, on the Setup tab under "Forecast record". Type a number of days; **0 keeps everything and never deletes**. It still defaults to 30 days and feeds the "Was it right?" chart only. Shortening it deletes the older rows on the next cycle and they cannot be rebuilt.

### Fixed

- **"Next expected change" no longer names an hour the forecast disagrees with.** That row, and the `Next change at` sensor with it, took its time from the "Out today" routine, which only counts days you reached one of your configured zones. A day out that never reached one of them therefore looked like a day nobody left, and the row fell back to a departure time measured on your other weekdays — naming an hour the 48-hour chart beside it read as you being home. It is now timed from a second routine built on leaving the house at all, which may only sharpen the forecast's own hour rather than replace it, and the row says how many of that weekday you actually went out on. "Out today", "Out departure" and "Out return" are unchanged. The new routine appears after the next training run; until then the row shows the forecast's own timing.
- The "Was it right?" chart now works when the add-on reads its history from InfluxDB; until now such installs recorded nothing at all. Existing `influx` installs start empty and fill over the following 30 days. There is still no local history archive on `influx`, so the first two cards on the Data tab still say so.
- A phone that stops reporting no longer counts as everybody being out. Those stretches are now recorded as unknown and left out of training instead of carrying the last known position forward. One person known to be at home still counts as the house being occupied.
- The Overview page now counts days of presence actually observed, rather than the age of the oldest thing in the archive, when it says how long is left before training, so a tracker that never reported no longer makes the add-on look ready days early.
- When something fails, the Data tab and the status API no longer repeat the underlying error. A message from a library can carry the file it was reading or the address of your broker, and both of those are readable by any Home Assistant user rather than only the ones listed in `admin_users`. The panel still says that something failed and when; the error itself now goes to the add-on log, where the Log tab shows it.

### Changed

- The models are rebuilt once on upgrade, because the ones on disk were fitted on the presence data this release corrects. Nothing is published until that finishes -- previously an upgrade like this could have left the sensors reading `unknown` until the next scheduled retrain, up to a week away.
- On first start after upgrading, the add-on re-reads the last few days of presence from Home Assistant's recorder to recover the gaps earlier versions discarded. This happens once, not on every restart.
- The first import from Home Assistant no longer asks the recorder for everything at once, which on a long `purge_keep_days` could return tens of megabytes on a small box. How much history you end up with is unchanged.
- The Overview page no longer says "steady" or "no change expected" when it simply has no prediction to give, and the horizon strip now distinguishes a horizon where the model lost to its baseline from one that has not trained yet. On a fresh install the old wording blamed a comparison that had never run.

## 0.2.2 - 2026-09-09

### Added

- The add-on can publish to a broker that is not a Supervisor add-on. Set `mqtt_host` (and port, user, password, ssl) in the Configuration tab and the add-on uses that broker; leave it empty and the Mosquitto add-on is used as before. Until now a household on EMQX or on a Mosquitto outside Supervisor could not receive the entities at all.

## 0.2.1 - 2026-09-09

### Added

- An AppArmor profile confining the add-on's writes to its own data directory, which also takes Supervisor's security rating to its cap of 8. It enforces rather than warns: the add-on refuses to start if the profile is wrong, which is the intended trade.
- **`admin_users`** — the Home Assistant users allowed to change the configuration or start a retrain. Ingress proved who the caller was and nothing then decided whether they were allowed to retrain the house. Empty by default, which is exactly how every existing install behaves today.
- Supervisor now restarts the add-on if its worker gets stuck or it could not reach Home Assistant at start-up. It used to report itself healthy in both cases.
- The device page in Home Assistant now shows the add-on's name, version and support link.
- The options on the Configuration tab have proper names and descriptions instead of raw keys.
- Edge is marked advanced and experimental, so it is only offered to users who have switched advanced mode on.

### Changed

- The add-on no longer runs as root. It takes ownership of its data directory on the first start after the change and then drops to an unprivileged user; if it cannot take ownership it says so in the log and carries on as root, rather than refusing to start.
- Internal tidying, with no change to any entity, option or panel page.

### Fixed

- A security update to one of the add-on's dependencies (pyarrow, CVE-2026-25087).
- `config.yaml` described the add-on's Home Assistant access as read-only. It never has been: the add-on creates and dismisses its own progress notification.
- The panel's per-horizon quality card failed to load for some horizons and showed an error instead. A figure that does not exist for a horizon now shows as a dash.
- A configuration save that is rejected no longer changes anything. A save with nobody ticked was refused, but had already emptied the list of people — so the add-on collected nobody's history from the next cycle until it was restarted.
- If Supervisor could not be asked which add-on this is at start-up — still booting after a host restart, say — the edge build fell back to stable's entity names and MQTT topics and kept them until it was restarted, which is precisely the collision that fallback warns about. It now keeps retrying, and publishes nothing until it knows.
- The stall watchdog could not see a training run that had itself hung; a train now has its own one-hour deadline. The status page also reports the MQTT connection accurately, and a good cycle clears the error a bad one left behind.
- `out_departure`, `out_return` and `next_change_at` were an hour out on the two clock-change days.
- One of the two 02:xx observations on the autumn clock-change day was thrown away rather than averaged.
- Removing a person no longer breaks the forecasts until the next scheduled train, which could be a week away. Changing the people or zones now starts a retrain straight away, and a removed person's entities leave Home Assistant instead of holding their last forecast forever.
- The add-on asked Home Assistant for far more history than it needed on every five-minute cycle — up to 400 days of it in the worst case. Each entity is now asked only for the stretch it is actually missing.
- A horizon could be served by a leftover model from an earlier training run after the latest run had dropped it.
- A model trained before a configuration change is now refused at load, with a line saying to retrain, instead of failing silently on every cycle.
- The decision to serve a horizon is now a fair comparison: the model and its baselines are scored on the same rows.
- The add-on no longer refuses to start when there is nothing to forecast yet — no `person` entity, or Home Assistant unreachable. It starts idle with the reason on the Setup tab, which is the page you need in order to fix it. Its configuration file is also written safely, so a power cut cannot leave an empty one behind.
- The "still learning" notification came back within five minutes of being dismissed, for as long as seven weeks. It is now sent only when something has actually changed: once a day while collecting, once when training starts, and dismissed once something ships.
- A TLS-only MQTT broker works now. Supervisor says whether the broker wants TLS and the add-on ignored it, connecting in plaintext.
- In the panel, the dropdown no longer clears what you have typed every ten seconds while it is open, and the "was it right?" and entity cards recover from an error without a page reload.
- A configuration change now takes effect on the live trigger subscription instead of waiting for a restart.
- A clean shutdown waits for the "offline" message to be sent, so the entities cannot be left showing as available under stale values.
- The training schedule is read on your household's clock rather than the container's, and a timezone the add-on cannot use is logged once instead of being quietly treated as UTC.
- The status page's zone scan no longer starts a second scan on every poll that lands during the first, and retries a failed one after a minute rather than a quarter of an hour.
- The explore endpoints clamp their day range consistently, and return a proper 404 for a horizon that does not exist.
- A partially built panel no longer crashes start-up; it is skipped with a warning.
- Collecting new history is faster on a large archive.

## 0.1.1 - 2026-09-05

### Fixed

- The add-on installed but would not start on a Raspberry Pi 4, dying immediately with `Illegal instruction` and no other explanation. A dependency shipped an ARM build that a Pi 4's processor cannot run; it is updated. (#1)

- Installing the add-on from the repository URL failed to build, with a Docker error that named neither the cause nor the file. The Ingress panel's compiled bundle was missing from the repository and is now included.

## 0.1.0 - 2026-09-05

First release, so everything is listed as added.

### Added

- **A 48-hour occupancy forecast, per person and for the house.** One `sensor.*_home_probability` carries the whole curve in its attributes, plus a flat sensor per horizon at +1, 2, 3, 6, 12, 24, 36 and 48 h. They arrive over MQTT discovery as ordinary Home Assistant entities — renameable, grouped into a device, usable anywhere. There is no custom integration to install.

- **A horizon publishes only where the forecast was measured to beat a simple baseline.** Where nothing beat it, the sensor reads `unknown` instead of guessing. A horizon can also be handed back later, because the baselines get better as your history grows — `served_by` on the status page says which horizons the model is currently serving.

- **`hours_until_away` and `hours_until_home`** — when the curve is expected to cross in either direction.

- **`next_change_at`** — the same answer as a timestamp rather than a wait, so an automation can act on it without doing the arithmetic itself.

- **`minutes_until_home`, while somebody is actually travelling.** A separate and much sharper model, accurate to about 5 minutes while somebody is closing in. It stays `unknown` when the person is stationary or moving away: that means "not travelling", not broken. `hours_until_home` is the one that answers all day.

- **`out_today`, `out_departure` and `out_return`** — how often this person goes out on this weekday, and the hours they usually leave and come back, as timestamps. A weekday they have never once gone out on publishes no hour at all rather than inventing an average one.

- **An Ingress panel.** Overview is who is home, what is expected to change and the 48-hour curves; Data walks through what the add-on has collected and what it built from it; Setup is where people, zones and the history source are ticked. Everything is served by the add-on itself — no CDN, no font service, nothing fetched from outside your house. The panel states the numbers and `DOCS.md` explains them, under `## Reading the panel`.

- **Forecast verification.** Every published forecast is recorded and later scored against what actually happened, kept for 30 days and charted in the panel. It is the only thing that will tell you the add-on has quietly stopped working.

- **A watchdog that can see a stuck worker.** If the add-on stops producing forecasts without raising an error, it now says so — on the status page, in the panel and in the log. An early outage published nothing for eleven hours with every health signal green.

- **Its own history archive.** Home Assistant's recorder keeps about ten days and long-term statistics do not cover presence at all, so the add-on keeps its own archive under `/data` from the moment it is installed — about 2.3 MB a year, never purged. Training starts at ten days. If you already archive to **InfluxDB**, `source: influx` trains from that history instead and is properly trained on the very first run.

- **Training is scheduled.** Daily while your history is short, weekly once more history has stopped changing the answer. A train takes a few minutes and forecasting carries on while it runs.

- **Optional night shading** on the forecast chart, driven by a `schedule.*` entity you already keep, so a dip at 03:00 reads differently from a dip at 15:00.

- **It runs on a `person` entity alone.** Proximity, tracked zones, a person group, a phone alarm and a country set in Home Assistant each add something and none of them is required. A missing signal is never an error, and the status page shows which ones are active.

- **Two add-ons, installable side by side.** Stable and Edge take their entity names and MQTT topics from their own add-on slug, so they never collide and there is nothing to configure.

- **`log_level`**, from `trace` to `fatal`. At `info` the add-on logs transitions and one heartbeat an hour, so silence for longer than an hour means it is not working.

- **Advisory only.** Nothing here changes anything in your house. It publishes sensors and, at most, a persistent notification. If you wire the forecast to your heating, check `predicted_at` and ignore a stale one, so that an outage degrades to your previous behaviour rather than to a cold house.

- `aarch64` and `amd64` only; a 32-bit Pi is not supported. The add-on builds from source on install, so the first install takes several minutes and a few hundred MB.
