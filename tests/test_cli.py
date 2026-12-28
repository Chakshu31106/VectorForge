import json
import numpy as np
import pytest
from vectorforge.cli import main

N, DIM = 300, 8

@pytest.fixture
def data(tmp_path):
    arr = np.random.default_rng(0).standard_normal((N, DIM)).astype(np.float32)
    np.save(tmp_path / "vectors.npy", arr)
    return arr


def build_ivf(tmp_path, *extra):
    return main(["build", "--vectors", str(tmp_path / "vectors.npy"),
                 "--output", str(tmp_path / "a.index"),
                 "--nlist", "10", "--seed", "0", *extra])


def search_json(tmp_path, capsys, *args):
    capsys.readouterr()  
    code = main(["search", "--index", str(tmp_path / "a.index"), "--json", *args])
    assert code == 0
    return json.loads(capsys.readouterr().out)


def test_build_info_search_flow(tmp_path, data, capsys):
    assert build_ivf(tmp_path) == 0
    out = capsys.readouterr().out
    assert "300 vectors" in out and "ivf" in out

    assert main(["info", "--index", str(tmp_path / "a.index")]) == 0
    info = capsys.readouterr().out
    assert "kind: ivf" in info and "vectors: 300" in info and "dim: 8" in info
    assert "clusters (nlist): 10" in info

    np.save(tmp_path / "q.npy", data[5])
    result = search_json(tmp_path, capsys, "--query", str(tmp_path / "q.npy"),
                         "--k", "3", "--nprobe", "10")
    assert len(result) == 1
    assert len(result[0]["results"]) == 3
    assert result[0]["results"][0]["id"] == 5


def test_inline_query_vector(tmp_path, data, capsys):
    build_ivf(tmp_path)
    inline = ",".join(repr(float(x)) for x in data[9])
    result = search_json(tmp_path, capsys, "--query-vector", inline,
                         "--k", "1", "--nprobe", "10")
    assert result[0]["results"][0]["id"] == 9


def test_batch_query_file(tmp_path, data, capsys):
    build_ivf(tmp_path)
    np.save(tmp_path / "q.npy", data[[1, 2, 3]])
    result = search_json(tmp_path, capsys, "--query", str(tmp_path / "q.npy"),
                         "--k", "1", "--nprobe", "10")
    assert [r["results"][0]["id"] for r in result] == [1, 2, 3]


def test_custom_ids_file(tmp_path, data, capsys):
    (tmp_path / "ids.txt").write_text("\n".join(f"doc-{i}" for i in range(N)) + "\n")
    assert build_ivf(tmp_path, "--ids", str(tmp_path / "ids.txt")) == 0
    np.save(tmp_path / "q.npy", data[7])
    result = search_json(tmp_path, capsys, "--query", str(tmp_path / "q.npy"),
                         "--k", "1", "--nprobe", "10")
    assert result[0]["results"][0]["id"] == "doc-7"


def test_brute_force_algo_ignores_nprobe(tmp_path, data, capsys):
    code = main(["build", "--vectors", str(tmp_path / "vectors.npy"),
                 "--output", str(tmp_path / "a.index"), "--algo", "brute",
                 "--metric", "euclidean"])
    assert code == 0
    assert main(["info", "--index", str(tmp_path / "a.index")]) == 0
    assert "kind: brute_force" in capsys.readouterr().out

    np.save(tmp_path / "q.npy", data[4])
    result = search_json(tmp_path, capsys, "--query", str(tmp_path / "q.npy"),
                         "--k", "2", "--nprobe", "3")
    assert result[0]["results"][0]["id"] == 4


def test_plain_text_output(tmp_path, data, capsys):
    build_ivf(tmp_path)
    np.save(tmp_path / "q.npy", data[2])
    capsys.readouterr()
    code = main(["search", "--index", str(tmp_path / "a.index"),
                 "--query", str(tmp_path / "q.npy"), "--k", "2", "--nprobe", "10"])
    assert code == 0
    out = capsys.readouterr().out
    assert "query 0:" in out and "id=2" in out


def test_missing_index_file_returns_error(tmp_path, capsys):
    assert main(["info", "--index", str(tmp_path / "nope.index")]) == 1
    assert "error" in capsys.readouterr().err


def test_missing_vectors_file_returns_error(tmp_path, capsys):
    code = main(["build", "--vectors", str(tmp_path / "nope.npy"),
                 "--output", str(tmp_path / "a.index")])
    assert code == 1
    assert "error" in capsys.readouterr().err


def test_vectors_must_be_2d(tmp_path, capsys):
    np.save(tmp_path / "flat.npy", np.ones(10))
    code = main(["build", "--vectors", str(tmp_path / "flat.npy"),
                 "--output", str(tmp_path / "a.index")])
    assert code == 1
    assert "2-D" in capsys.readouterr().err


def test_wrong_number_of_ids_returns_error(tmp_path, data, capsys):
    (tmp_path / "ids.txt").write_text("a\nb\nc\n")
    assert build_ivf(tmp_path, "--ids", str(tmp_path / "ids.txt")) == 1
    assert "error" in capsys.readouterr().err


def test_bad_inline_query_vector(tmp_path, data, capsys):
    build_ivf(tmp_path)
    capsys.readouterr()
    code = main(["search", "--index", str(tmp_path / "a.index"),
                 "--query-vector", "a,b,c"])
    assert code == 1
    assert "comma-separated" in capsys.readouterr().err


def test_query_dimension_mismatch(tmp_path, data, capsys):
    build_ivf(tmp_path)
    capsys.readouterr()
    code = main(["search", "--index", str(tmp_path / "a.index"),
                 "--query-vector", "1,2,3"])
    assert code == 1
    assert "error" in capsys.readouterr().err


def test_invalid_k_returns_error(tmp_path, data, capsys):
    build_ivf(tmp_path)
    capsys.readouterr()
    code = main(["search", "--index", str(tmp_path / "a.index"),
                 "--query-vector", ",".join(["0"] * DIM), "--k", "0"])
    assert code == 1


def test_argparse_usage_errors_exit_with_code_2(tmp_path):
    with pytest.raises(SystemExit) as e:
        main([])                                     
    assert e.value.code == 2

    with pytest.raises(SystemExit) as e:               
        main(["search", "--index", "x", "--query", "q.npy", "--query-vector", "1,2"])
    assert e.value.code == 2

    with pytest.raises(SystemExit) as e:                   
        main(["search", "--index", "x"])
    assert e.value.code == 2