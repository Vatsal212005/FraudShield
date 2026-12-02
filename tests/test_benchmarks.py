from pathlib import Path

import pandas as pd

from fraudshield.preprocessing import elliptic_tx, elliptic_wallet, handbook, ieee


def test_ieee_labels_and_opaque_derived_fields_never_enter_features(tmp_path: Path):
    frame = pd.DataFrame({
        "TransactionID": [1, 2, 3], "TransactionDT": [1, 61, 61], "isFraud": [0, 1, 0],
        "TransactionAmt": [10, 20, 40], "ProductCD": ["W", "W", "W"], "card1": [1, 1, 1],
        "card2": [2, 2, 2], "card3": [3, 3, 3], "card5": [5, 5, 5], "addr1": [10, 10, 10],
        "card4": ["visa", "visa", "visa"], "card6": ["debit", "debit", "debit"],
        "dist1": [1, 2, 3], "V1": [0, 1, 0],
    })
    pd.DataFrame({"TransactionID": [1], "DeviceType": ["mobile"]}).to_csv(tmp_path / "train_identity.csv", index=False)
    path = tmp_path / "train_transaction.csv"
    frame.to_csv(path, index=False)
    original = ieee(tmp_path, None)
    frame["isFraud"] = 1 - frame["isFraud"]
    frame["V1"] = frame["isFraud"] * 10000
    frame["dist1"] = frame["isFraud"] * 10000
    frame.to_csv(path, index=False)
    modified = ieee(tmp_path, None)
    pd.testing.assert_frame_equal(original.frame, modified.frame)
    assert original.frame["card_proxy_mean_amount"].tolist() == [0.0, 10.0, 10.0]
    assert list(original.labels) != list(modified.labels)


def test_handbook_target_and_scenario_never_enter_features(tmp_path: Path):
    frame = pd.DataFrame({
        "TRANSACTION_ID": [1, 2, 3], "TX_DATETIME": pd.date_range("2018-04-01", periods=3, freq="30s"),
        "CUSTOMER_ID": ["a", "a", "b"], "TERMINAL_ID": ["t", "t", "t"],
        "TX_AMOUNT": [10, 15, 90], "TX_FRAUD": [0, 0, 1], "TX_FRAUD_SCENARIO": [0, 0, 3],
    })
    path = tmp_path / "2018-04-01.pkl"
    frame.to_pickle(path)
    original = handbook(tmp_path, None)
    frame["TX_FRAUD"] = 1 - frame["TX_FRAUD"]
    frame["TX_FRAUD_SCENARIO"] = [3, 2, 1]
    frame.to_pickle(path)
    modified = handbook(tmp_path, None)
    pd.testing.assert_frame_equal(original.frame, modified.frame)
    assert original.frame["terminal_count_1m"].tolist() == [0, 1, 2]
    assert list(original.labels) != list(modified.labels)


def test_elliptic_keeps_unknowns_out_and_delays_visibility_of_later_graph_edges(tmp_path: Path):
    files = {
        "txs_features.csv": "txId,Time step,Aggregated_feature_1\n1,1,0\n2,1,1\n3,2,100\n",
        "txs_classes.csv": "txId,class\n1,3\n2,1\n3,2\n",
        "txs_edgelist.csv": "txId1,txId2\n1,2\n2,3\n",
        "AddrTx_edgelist.csv": "input_address,txId\na,1\nb,2\na,3\n",
        "TxAddr_edgelist.csv": "txId,output_address\n1,b\n2,c\n3,d\n",
        "wallets_classes.csv": "address,class\na,1\nb,3\nc,2\nd,unknown\n",
        "wallets_features.csv": "address,Time step,total_txs\na,1,9\nb,1,99\nc,1,0\na,2,999\n",
    }
    for filename, content in files.items():
        (tmp_path / filename).write_text(content, encoding="utf-8")
    original_tx = elliptic_tx(tmp_path, None)
    original_wallet = elliptic_wallet(tmp_path, None)
    assert original_tx.labels.tolist() == [1, 0]
    assert original_wallet.labels.tolist() == [1, 0]
    assert original_tx.frame["parent_count"].tolist() == [1, 1]
    assert original_wallet.frame["current_tx_degree"].tolist() == [1, 1]
    (tmp_path / "txs_edgelist.csv").write_text(files["txs_edgelist.csv"] + "1,3\n", encoding="utf-8")
    (tmp_path / "AddrTx_edgelist.csv").write_text(files["AddrTx_edgelist.csv"] + "c,3\n", encoding="utf-8")
    modified_tx = elliptic_tx(tmp_path, None)
    modified_wallet = elliptic_wallet(tmp_path, None)
    pd.testing.assert_series_equal(original_tx.frame.iloc[0], modified_tx.frame.iloc[0])
    pd.testing.assert_frame_equal(original_wallet.frame, modified_wallet.frame)
    assert modified_tx.frame.iloc[1]["parent_count"] == 2
