import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

class T5Dataset(Dataset):
    def __init__(self, data_folder, split):
        self.data_folder = data_folder
        self.split = split
        
        self.tokenizer = T5TokenizerFast.from_pretrained("t5-small")
        
        # Load NL and SQL
        self.x = self.load_lines(os.path.join(data_folder, f"{split}.nl"))
        if split != "test":
            self.y = self.load_lines(os.path.join(data_folder, f"{split}.sql"))
        else:
            self.y = None
        
        # Process into token ids
        self.encoder_inputs, self.decoder_inputs, self.decoder_targets = \
            self.process_data(self.x, self.y, self.tokenizer, split)

    def load_lines(self, path):
        with open(path, "r") as f:
            return [line.strip() for line in f.readlines()]

    def process_data(self, nl_list, sql_list, tokenizer, split):
        encoder_inputs = []
        decoder_inputs = []
        decoder_targets = []

        # ★★★ 定义 flight database 的 schema（硬编码即可）★★★
        schema_text = (
            "Database schema: "
            "Tables: flight, airport, airline, date_day, month, day_of_week. "
            "Columns: "
            "flight.flight_id, flight.airline_id, flight.flight_no, flight.source_airport, flight.dest_airport, "
            "flight.departure_time, flight.arrival_time, flight.day_id, flight.month_id, flight.year, "
            "airport.airport_code, airport.airport_city, airport.airport_state, "
            "airline.airline_id, airline.airline_name, "
            "date_day.day_id, date_day.day_no, date_day.month_id, "
            "month.month_id, month.month_name, "
            "day_of_week.day_of_week_id, day_of_week.day_name. "
        )

        for i, nl in enumerate(nl_list):
            # ★★★ schema-aware prompt ★★★
            enc_text = (
                "Translate the question into SQL using the database schema. "
                + schema_text
                + " Question: " + nl
            )

            enc = tokenizer(
                enc_text,
                max_length=512,
                padding=False,
                truncation=True,
                return_tensors=None
            )["input_ids"]
            encoder_inputs.append(torch.tensor(enc, dtype=torch.long))

            # Decoder (same as before)
            if split != "test":
                sql = sql_list[i]
                dec = tokenizer(
                    sql,
                    max_length=256,
                    padding=False,
                    truncation=True,
                    return_tensors=None
                )["input_ids"]

                decoder_inputs.append(torch.tensor([tokenizer.pad_token_id] + dec[:-1], dtype=torch.long))
                decoder_targets.append(torch.tensor(dec, dtype=torch.long))

        return encoder_inputs, decoder_inputs, decoder_targets



    def __len__(self):
        return len(self.encoder_inputs)

    def __getitem__(self, idx):
        if self.split == "test":
            return self.encoder_inputs[idx]
        return self.encoder_inputs[idx], self.decoder_inputs[idx], self.decoder_targets[idx]

def normal_collate_fn(batch):
    encoder_seqs = [x[0] for x in batch]
    decoder_inputs = [x[1] for x in batch]
    decoder_targets = [x[2] for x in batch]

    encoder_pad = pad_sequence(encoder_seqs, batch_first=True, padding_value=PAD_IDX)
    decoder_in_pad = pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_tgt_pad = pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_IDX)

    encoder_mask = (encoder_pad != PAD_IDX).long()

    initial_decoder_inputs = decoder_in_pad[:, 0].unsqueeze(1)

    return encoder_pad, encoder_mask, decoder_in_pad, decoder_tgt_pad, initial_decoder_inputs


def test_collate_fn(batch):
    encoder_pad = pad_sequence(batch, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_pad != PAD_IDX).long()
    initial_decoder_inputs = torch.zeros((len(batch), 1), dtype=torch.long)
    return encoder_pad, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = "data"
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    # TODO
    return train_x, train_y, dev_x, dev_y, test_x