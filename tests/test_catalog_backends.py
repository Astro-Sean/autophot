"""Regression tests for the catalog-acquisition adversarial review.

Each test pins one confirmed criticism: schema assumptions that silently
no-op (APASS ``cls``, TIC ``objType``, the 2MASS dual-table resolution),
the combined build's fail-stop on partially covered member catalogs,
epoch-mixed rows from clean(), the RefCat2 local cone's missing RA wrap,
the ``max_distance`` ratchet, process-global astroquery mutation, the
unbounded CasJobs wait, phantom sources counted as usable calibrators by
the optimizer, and the wrong-band Pan-STARRS ``w`` mapping.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import autophot.calibration.catalog as catalog_mod
from autophot.calibration.catalog import (
    Catalog,
    _blended_neighbor_drop_mask,
    _monitor_casjobs,
    _warn_missing_gate_columns,
)

CENTER = SkyCoord(150.0, 30.0, unit="deg")


def _make_catalog(tmp_path, **overrides):
    input_yaml = {
        "wdir": str(tmp_path),
        "target_name": "T1",
        "target_ra": CENTER.ra.deg,
        "target_dec": CENTER.dec.deg,
        "imageFilter": "r",
        "catalog": {"use_catalog": "auto", "max_distance": 10},
        "zeropoint": {"bright_mag_limit": 11.0, "faint_mag_limit": 22.0},
    }
    input_yaml.update(overrides)
    return Catalog(input_yaml=input_yaml)


def _ps1_frame(rows):
    """(ra, dec, rMeanPSFMag, rMeanPSFMagErr) rows."""
    return pd.DataFrame(
        {
            "raMean": [r[0] for r in rows],
            "decMean": [r[1] for r in rows],
            "rMeanPSFMag": [r[2] for r in rows],
            "rMeanPSFMagErr": [r[3] for r in rows],
        }
    )


def _vizier_table(colnames, name):
    t = Table({c: np.arange(3, dtype=float) + 1 for c in colnames})
    t.meta["name"] = name
    return t


class TestBuildCompleteCatalog:
    """download() raises on empty coverage, so a member with no footprint
    used to kill the whole build; the None-continue guard was dead code."""

    def test_failed_member_skipped(self, tmp_path, monkeypatch):
        def fake_download(self, target_coords, catalogName=None, **kw):
            if catalogName == "refcat":
                raise RuntimeError("no coverage: dec < -30")
            return _ps1_frame([(150.0, 30.0, 15.0, 0.01)])

        monkeypatch.setattr(Catalog, "download", fake_download)
        cat = _make_catalog(tmp_path)
        out = cat.build_complete_catalog(
            CENTER, catalog_list=["refcat", "pan_starrs"], radius=10
        )
        assert len(out) == 1
        assert np.isfinite(out["r"].iloc[0])

    def test_clean_none_member_skipped(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            Catalog,
            "download",
            lambda self, *a, **k: _ps1_frame([(150.0, 30.0, 15.0, 0.01)]),
        )
        monkeypatch.setattr(Catalog, "clean", lambda self, *a, **k: None)
        cat = _make_catalog(tmp_path)
        out = cat.build_complete_catalog(
            CENTER, catalog_list=["pan_starrs", "apass"], radius=10
        )
        assert out.empty

    def test_all_failed_writes_no_cache(self, tmp_path, monkeypatch):
        def fake_download(self, *a, **k):
            raise RuntimeError("service down")

        monkeypatch.setattr(Catalog, "download", fake_download)
        cat = _make_catalog(tmp_path)
        out = cat.build_complete_catalog(
            CENTER, catalog_list=["refcat", "apass"], radius=10
        )
        assert out.empty
        csvs = list(
            (tmp_path / "catalog_queries" / "custom_builds").glob("*.csv")
        )
        assert csvs == []


class TestTwoMassTableSelect:
    """'2mass' resolves to PSC (II/246) AND XSC (VII/233) on VizieR; the
    XSC has no Jmag/Qflg - taking table[0] is fragile-by-construction."""

    def test_psc_selected_by_columns(self, tmp_path, monkeypatch):
        xsc = _vizier_table(
            ["RAJ2000", "DEJ2000", "J.ext", "K.ext"], "VII/233/xsc"
        )
        psc = Table(
            {
                c: np.arange(3, dtype=float) + 1
                for c in [
                    "RAJ2000",
                    "DEJ2000",
                    "Jmag",
                    "e_Jmag",
                    "Hmag",
                    "e_Hmag",
                    "Kmag",
                    "e_Kmag",
                ]
            }
        )
        # Real VizieR Qflg is a 3-char string like "AAA", one letter
        # per J/H/Ks band.
        psc["Qflg"] = ["AAA", "AAB", "ABC"]
        psc.meta["name"] = "II/246/out"
        monkeypatch.setattr(
            catalog_mod, "vizier_query_region", lambda *a, **k: [xsc, psc]
        )
        cat = _make_catalog(tmp_path)
        out = cat.download(CENTER, "2mass", radius=10, target_name="T1")
        assert "Jmag" in out.columns

    def test_missing_qflg_warns(self, tmp_path, monkeypatch, caplog):
        # A schema without the gate column must not pass silently.
        psc = _vizier_table(
            ["RAJ2000", "DEJ2000", "Jmag", "e_Jmag"], "II/246/out"
        )
        monkeypatch.setattr(
            catalog_mod, "vizier_query_region", lambda *a, **k: [psc]
        )
        cat = _make_catalog(tmp_path)
        with caplog.at_level(logging.WARNING):
            cat.download(CENTER, "2mass", radius=10, target_name="T1")
        assert "Qflg" in caplog.text


class TestGateColumnWarnings:
    def test_skymapper_missing_gate_cols_warn(self, caplog):
        catalog_mod._GATE_WARNED.clear()
        df = pd.DataFrame({"ra": [1.0], "dec": [2.0]})
        with caplog.at_level(logging.WARNING):
            missing = _warn_missing_gate_columns(df, "skymapper")
        assert missing
        assert "class_star" in caplog.text

    def test_present_gate_cols_quiet(self, caplog):
        catalog_mod._GATE_WARNED.clear()
        df = pd.DataFrame(
            {"class_star": [0.9], "flags": [0], "ngood": [3]}
        )
        with caplog.at_level(logging.WARNING):
            missing = _warn_missing_gate_columns(df, "skymapper")
        assert not missing


class TestTicObjType:
    """TIC objType is a string ('STAR'), not the 0x300000 bitmask the
    numeric comparison assumed - the star cut never fired."""

    def test_string_objtype_filters_nonstars(self, tmp_path, monkeypatch):
        import astroquery.mast

        tbl = Table()
        tbl["ID"] = [1, 2, 3]
        tbl["ra"] = [150.0, 150.001, 150.002]
        tbl["dec"] = [30.0, 30.001, 30.002]
        tbl["objType"] = ["STAR", "EXT-SRC", "STAR"]
        tbl["rmag"] = [15.0, 16.0, 15.5]
        tbl["e_rmag"] = [0.01] * 3
        tbl["Tmag"] = [15.0, 16.0, 15.5]
        tbl["e_Tmag"] = [0.01] * 3
        monkeypatch.setattr(
            astroquery.mast.Catalogs, "query_region", lambda *a, **k: tbl
        )
        cat = _make_catalog(tmp_path)
        out = cat.download(CENTER, "tic", radius=10, target_name="T1")
        assert len(out) == 2


class TestGaiaStaleCache:
    """Pre-propagation Gaia caches (no pmra/pmdec) and GaiaXPy-fallback
    caches (no SdssStd columns) must not silently persist."""

    def _download(self, cat, monkeypatch, calls):
        def fake_gaia(self, **kw):
            calls.append(1)
            return pd.DataFrame(
                {
                    "ra": [150.0],
                    "dec": [30.0],
                    "pmra": [0.0],
                    "pmdec": [0.0],
                    "parallax": [1.0],
                    "SdssStd_mag_g": [15.0],
                }
            )

        monkeypatch.setattr(
            Catalog, "gaia_synthetic_photometry", fake_gaia
        )
        return cat.download(CENTER, "gaia", radius=10, target_name="T1")

    def test_missing_pm_columns_redownloads(self, tmp_path, monkeypatch):
        cat = _make_catalog(tmp_path, catalog={"use_catalog": "gaia"})
        calls = []
        self._download(cat, monkeypatch, calls)
        cache = next(
            (tmp_path / "catalog_queries" / "gaia").rglob("*.csv")
        )
        # Simulate a cache written before proper-motion columns existed.
        df = pd.read_csv(cache)
        df.drop(columns=["pmra", "pmdec", "parallax"]).to_csv(
            cache, index=False
        )
        calls.clear()
        out = self._download(cat, monkeypatch, calls)
        assert calls, "stale Gaia cache without pm columns was reused"
        assert "pmra" in out.columns

    def test_marked_fallback_cache_kept(self, tmp_path, monkeypatch):
        cat = _make_catalog(tmp_path, catalog={"use_catalog": "gaia"})
        calls = []
        self._download(cat, monkeypatch, calls)
        cache = next(
            (tmp_path / "catalog_queries" / "gaia").rglob("*.csv")
        )
        # Explicitly marked GaiaXPy fallback: honest, must not re-download.
        df = pd.read_csv(cache)
        df.drop(columns=["SdssStd_mag_g"]).to_csv(cache, index=False)
        df = pd.read_csv(cache)
        df["xp_fallback"] = True
        df.to_csv(cache, index=False)
        calls.clear()
        out = self._download(cat, monkeypatch, calls)
        assert not calls
        assert "xp_fallback" in out.columns

    def test_unmarked_bandless_cache_redownloads(
        self, tmp_path, monkeypatch
    ):
        cat = _make_catalog(tmp_path, catalog={"use_catalog": "gaia"})
        calls = []
        self._download(cat, monkeypatch, calls)
        cache = next(
            (tmp_path / "catalog_queries" / "gaia").rglob("*.csv")
        )
        # A pre-fix fallback file: pm columns present but no synthetic
        # photometry and no fallback marker - must be refreshed once.
        df = pd.read_csv(cache)
        df.drop(columns=["SdssStd_mag_g"]).to_csv(cache, index=False)
        calls.clear()
        out = self._download(cat, monkeypatch, calls)
        assert calls


class TestPropagatedEpoch:
    """clean() propagated proper motions into x_pix but left RA/DEC at
    J2016.0 - one row carried two epochs."""

    def _wcs(self):
        w = WCS(naxis=2)
        w.wcs.crval = [150.0, 30.0]
        w.wcs.crpix = [500.5, 500.5]
        w.wcs.cdelt = [-0.0002778, 0.0002778]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        return w

    def test_output_radec_at_obs_epoch(self, tmp_path):
        cat = Catalog(
            input_yaml={
                "imageFilter": "r",
                "fpath": str(tmp_path / "x.fits"),
                "target_ra": 150.0,
                "target_dec": 30.0,
                "mjd": 61000.0,  # ~10 yr after J2016.0
                "catalog": {"max_distance": 60},
            }
        )
        df = pd.DataFrame(
            {
                "ra": [150.0],
                "dec": [30.0],
                "pmra": [3600.0],  # mas/yr -> ~10 arcsec of motion
                "pmdec": [0.0],
                "parallax": [10.0],
                "SdssStd_mag_r": [15.0],
                "SdssStd_mag_error_r": [0.01],
            }
        )
        out = cat.clean(df, catalogName="gaia", image_wcs=self._wcs())
        assert out is not None
        assert abs(out["RA"].iloc[0] - 150.0) > 1.0 / 3600.0


class TestLocalRefcatWrap:
    """The local cone filter missed RA-wrap: dRA of -359.8 deg never fits
    inside a 0.5 deg cone."""

    def _zone_csv(self, tmp_path):
        d = tmp_path / "refcat"
        d.mkdir()
        cols = [
            "RA", "Dec", "g", "dg", "r", "dr", "i", "di",
            "z", "dz", "J", "dJ", "H", "dH", "K", "dK",
        ]
        rows = [[ra, 30.0] + [15.0, 0.05] * 7 for ra in (359.9, 0.1)]
        pd.DataFrame(rows, columns=cols).to_csv(d / "zone.csv", index=False)
        return d

    def test_sources_across_ra_zero_kept(self, tmp_path):
        cat = _make_catalog(tmp_path)
        out = cat.fetch_refcat2_local(
            self._zone_csv(tmp_path), ra=359.95, dec=30.0, sr=0.5,
            nsources=100,
        )
        assert out is not None
        assert len(out) == 2


class TestUnknownCatalog:
    def test_raises_value_error_not_sys_exit(self, tmp_path):
        cat = _make_catalog(tmp_path)
        with pytest.raises(ValueError):
            cat.download(CENTER, "bogus_backend", radius=10, target_name="T1")


class TestMaxDistanceRatchet:
    """The upward-only mutation of input_yaml['catalog']['max_distance']
    let one wide field loosen the cut for every later image."""

    def test_small_region_restores_cut(self, tmp_path):
        csv = tmp_path / "custom.csv"
        pd.DataFrame(
            {
                "ra": [150.0],
                "dec": [30.0],
                "r": [15.0],
                "r_err": [0.01],
            }
        ).to_csv(csv, index=False)
        cat = _make_catalog(
            tmp_path,
            catalog={
                "use_catalog": "custom",
                "max_distance": 10,
                "catalog_custom_fpath": str(csv),
            },
        )
        cat.download(
            CENTER,
            "custom",
            region={"ra": 151.0, "dec": 31.0, "radius_arcmin": 40.0},
            target_name="T1",
        )
        assert cat.input_yaml["catalog"]["max_distance"] > 10
        cat.download(
            CENTER,
            "custom",
            region={"ra": 150.0, "dec": 30.0, "radius_arcmin": 5.0},
            target_name="T1",
        )
        assert cat.input_yaml["catalog"]["max_distance"] == pytest.approx(
            10.0
        )


class TestVizierGlobals:
    """Vizier.ROW_LIMIT=-1 and VIZIER_SERVER were mutated process-wide for
    the remainder of the run."""

    def test_query_region_restores_globals(self, monkeypatch):
        from astroquery.vizier import Vizier, VizierClass
        from autophot.core import functions as funcs

        # Patch the class method: the helper queries a configured copy,
        # not the shared Vizier singleton.
        monkeypatch.setattr(
            VizierClass, "query_region", lambda self, *a, **k: "OK"
        )
        old_server = Vizier.VIZIER_SERVER
        Vizier.ROW_LIMIT = 50
        out = funcs.vizier_query_region(
            CENTER, radius=None, catalog="apass"
        )
        assert out == "OK"
        assert Vizier.ROW_LIMIT == 50
        assert Vizier.VIZIER_SERVER == old_server


class TestCasjobsMonitor:
    """MastCasJobs.monitor() polls forever; the replacement must bound
    the wait."""

    class _RunningJob:
        def status(self, jobid):
            return (1, "RUNNING")

    class _DoneJob:
        def status(self, jobid):
            return (5, "DONE")

    def test_times_out(self):
        with pytest.raises(TimeoutError):
            _monitor_casjobs(
                self._RunningJob(), 1, poll_sec=0.01, max_wait_sec=0.05
            )

    def test_returns_on_done(self):
        assert (
            _monitor_casjobs(
                self._DoneJob(), 1, poll_sec=0.01, max_wait_sec=1.0
            )[0]
            == 5
        )


class TestCleanNumericColumns:
    """An object-dtype band column crashed np.isfinite inside the broad
    except -> clean() returned None for the whole image."""

    def test_object_dtype_band_column(self, tmp_path):
        cat = Catalog(
            input_yaml={
                "imageFilter": "r",
                "fpath": str(tmp_path / "x.fits"),
                "catalog": {"use_catalog": "custom"},
            }
        )
        df = pd.DataFrame(
            {
                "ra": [150.0, 150.01],
                "dec": [30.0, 30.0],
                "r": ["15.0", "16.0"],
                "r_err": ["0.01", "0.02"],
            }
        )
        out = cat.clean(df, catalogName="custom")
        assert out is not None
        assert len(out) == 2


class TestStarshapeEdge:
    """All-invalid cutouts left stars empty -> division/index crash when
    save_cutout_plot is on."""

    def test_no_valid_cutouts_returns_catalog(self, tmp_path):
        cat = Catalog(
            input_yaml={
                "save_cutout_plot": True,
                "fpath": str(tmp_path / "cutouts.png"),
            }
        )
        image = np.zeros((50, 50))
        df = pd.DataFrame(
            {"x_pix": [500.0, 600.0], "y_pix": [500.0, 600.0]}
        )
        out = cat.check_starshape(image, df)
        assert len(out) == 2


class TestOptimizerPhantomScoring:
    """update_names_only skips the blend cut, so phantom PS1 entries were
    counted as usable calibrators and biased the catalog choice."""

    def test_phantom_not_counted(self, tmp_path, monkeypatch):
        cosd = np.cos(np.radians(30.0))

        def fake_download(self, target_coords, catalogName=None, **kw):
            return _ps1_frame(
                [
                    (150.0, 30.0, 12.7, 0.01),
                    (150.0 + 2.0 / 3600.0 / cosd, 30.0, 17.1, 0.02),
                    (150.01, 30.01, 18.0, 0.02),
                ]
            )

        monkeypatch.setattr(Catalog, "download", fake_download)
        cat = _make_catalog(tmp_path)
        out = cat.find_optimized_catalog(
            CENTER, images=[], bands=["r"], catalog_names=["pan_starrs"]
        )
        row = out["report"][
            (out["report"].catalog == "pan_starrs")
            & (out["report"].band == "r")
        ]
        # The 17.1-mag phantom within 2 arcsec of the 12.7 star must not
        # count as a usable calibrator.
        assert row["n_usable"].iloc[0] == 2


class TestBlendMaskHelper:
    def test_matches_drop_function(self):
        cosd = np.cos(np.radians(30.0))
        ra = np.array(
            [150.0, 150.0 + 2.0 / 3600.0 / cosd, 150.1, 150.1]
        )
        dec = np.array([30.0, 30.0, 30.1, 30.1])
        mags = np.array([12.7, 17.1, 18.0, 14.0])
        mask = _blended_neighbor_drop_mask(ra, dec, mags, 6.0, 3.0)
        # index 1: 2" from a 4.4-mag-brighter source 0 -> drop.
        # index 2: coincident with a 4.0-mag-brighter source 3 -> drop.
        # index 3: brighter member of its pair -> keep.
        assert mask.tolist() == [False, True, True, False]

    def test_cand_mask_subset(self):
        cosd = np.cos(np.radians(30.0))
        ra = np.array([150.0, 150.0 + 2.0 / 3600.0 / cosd])
        dec = np.array([30.0, 30.0])
        mags = np.array([12.7, 17.1])
        mask = _blended_neighbor_drop_mask(
            ra, dec, mags, 6.0, 3.0, cand_mask=np.array([False, True])
        )
        assert mask.tolist() == [False, True]


class TestPanstarrsWBand:
    """w was mapped to rMeanPSFMag - a wrong-band calibration for genuine
    w-band images."""

    def test_w_not_mapped(self):
        from autophot.core.functions import AutophotYaml, data_path

        db = AutophotYaml(data_path("catalog.yml")).load()
        assert "w" not in db["panstarrs"]
        assert "w_err" not in db["panstarrs"]


class TestRefcatOptimizerGate:
    """refcat was only admitted to the auto scan with MAST credentials,
    although the VizieR and local backends need none."""

    def test_vizier_backend_admitted_without_creds(
        self, tmp_path, monkeypatch
    ):
        calls = []

        def fake_download(self, target_coords, catalogName=None, **kw):
            calls.append(catalogName)
            return pd.DataFrame(
                {
                    "RA": [150.0],
                    "Dec": [30.0],
                    "g": [15.0],
                    "dg": [0.01],
                    "r": [15.0],
                    "dr": [0.01],
                }
            )

        monkeypatch.setattr(Catalog, "download", fake_download)
        monkeypatch.setattr(
            Catalog, "_gaia_xp_cone_source_count", lambda self, region: 0
        )
        cat = _make_catalog(
            tmp_path,
            catalog={"use_catalog": "auto", "refcat_backend": "vizier"},
        )
        out = cat.find_optimized_catalog(CENTER, images=[], bands=["r"])
        assert "refcat" in calls

    def test_local_dir_admitted_without_creds(
        self, tmp_path, monkeypatch
    ):
        calls = []

        def fake_download(self, target_coords, catalogName=None, **kw):
            calls.append(catalogName)
            return pd.DataFrame(
                {
                    "RA": [150.0],
                    "Dec": [30.0],
                    "g": [15.0],
                    "dg": [0.01],
                    "r": [15.0],
                    "dr": [0.01],
                }
            )

        monkeypatch.setattr(Catalog, "download", fake_download)
        monkeypatch.setattr(
            Catalog, "_gaia_xp_cone_source_count", lambda self, region: 0
        )
        d = tmp_path / "refcat_local"
        d.mkdir()
        cat = _make_catalog(
            tmp_path,
            catalog={
                "use_catalog": "auto",
                "refcat_backend": "local",
                "refcat_local_dir": str(d),
            },
        )
        cat.find_optimized_catalog(CENTER, images=[], bands=["r"])
        assert "refcat" in calls

    def test_casjobs_backend_still_needs_creds(
        self, tmp_path, monkeypatch
    ):
        calls = []

        def fake_download(self, target_coords, catalogName=None, **kw):
            calls.append(catalogName)
            return pd.DataFrame({"ra": [150.0], "dec": [30.0]})

        monkeypatch.setattr(Catalog, "download", fake_download)
        monkeypatch.setattr(
            Catalog, "_gaia_xp_cone_source_count", lambda self, region: 0
        )
        cat = _make_catalog(
            tmp_path,
            catalog={"use_catalog": "auto", "refcat_backend": "casjobs"},
        )
        cat.find_optimized_catalog(CENTER, images=[], bands=["r"])
        assert "refcat" not in calls


class TestLegacyNsources:
    def test_config_forwarded(self, tmp_path, monkeypatch):
        seen = {}

        def fake_query(self, **kw):
            seen.update(kw)
            return pd.DataFrame({"ra": [150.0], "dec": [30.0]})

        monkeypatch.setattr(Catalog, "query_legacy_survey", fake_query)
        cat = _make_catalog(
            tmp_path,
            catalog={"use_catalog": "legacy", "legacy_nsources": 250},
        )
        cat.download(CENTER, "legacy", radius=10, target_name="T1")
        assert seen.get("nsources") == 250
