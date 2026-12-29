# Copyright © 2021-2025 Eduardo Vieira de Souza
# Copyright © 2021-2025 Adriana Canedo
# Copyright © 2021-2025 Cristiano Valim Bizarro
#
# This file is part of uProteInS.
#
# uProteInS is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# uProteInS is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# uProteInS. If not, see <https://www.gnu.org/licenses/>.


import sqlite3
import os

from Bio import SeqIO
from .orflib import ORFCollection
from .conversion import *
from .frame_translation import *


class DatabaseGenerator(object):
    """ Generates a database to manage all ORFs predicted using Genome or TranscriptomeTranslator classes. It can
    create either a SQL .db or a .xlsl to store the ORFs. the 'name' argument will determine the name of the file to be
    created. 'db_type' is either 'sql' or a 'df'. """
    def __init__(self, name="database", db_type='sql'):
        self.db = None
        self.__check_db_type(db_type, name)

    def __check_db_type(self, db_type, name):
        if db_type == 'sql':
            self.db = SQLDatabase(name)
        elif db_type == 'fasta':
            pass
        else:
            print("Inform a valid database type. It must be either 'sql',  'fasta' or 'df' (in case of a pandas "
                  "Data Frame. ")

    def add_orfs(self, orfs):
        """ Adds ORFs to the database. Provide the ORF object for this function. """
        self.db.add_orfs(orfs)
        return self

    def retrieve(self):
        data = self.db.retrieve()
        return data

    def to_fasta(self, filename="db_orfs.fasta", identifier='g'):
        """ Writes and entries and sequences inside the database to a fasta file. """
        data = self.retrieve()
        to_write = [f">{identifier}{orf[1]}_{orf[4]}-{orf[5]}_{orf[6]}\n{orf[2]}\n" for orf in data]
        with open(filename, 'w') as fa:
            fa.writelines(to_write)


class FastaDatabase(object):
    def __init__(self):
        pass


class SQLDatabase(object):
    SCHEMA_VERSION = "2.0.0"

    def __init__(self, name):
        self.name = name if str(name).endswith(".db") else f'{name}.db'
        self.__create_database()

    def __connect(self):
        conn = sqlite3.connect(self.name)
        return conn

    def __create_database(self):
        conn = self.__connect()
        try:
            with conn:
                conn.execute(
                    '''CREATE TABLE IF NOT EXISTS metadata(
                        KEY   TEXT PRIMARY KEY NOT NULL,
                        VALUE TEXT NOT NULL
                    );'''
                )
                conn.execute(
                    "INSERT OR REPLACE INTO metadata(KEY, VALUE) VALUES ('schema_version', ?);",
                    (self.SCHEMA_VERSION,),
                )
                conn.execute(
                    '''CREATE TABLE IF NOT EXISTS ORFOME(
                        ID     INT  PRIMARY KEY NOT NULL,
                        NAME   TEXT NOT NULL,
                        SEQ    TEXT NOT NULL,
                        LENGTH INT  NOT NULL,
                        START  INT  NOT NULL,
                        END    INT  NOT NULL,
                        STRAND TEXT NOT NULL
                    );'''
                )
        finally:
            conn.close()
        return self

    def add_orfs(self, orfs):
        """Replace ORFOME table atomically on every run so stale ORFs never leak (BUG-16C)."""
        conn = self.__connect()
        try:
            with conn:
                conn.execute("DROP TABLE IF EXISTS ORFOME;")
                conn.execute(
                    '''CREATE TABLE ORFOME(
                        ID     INT  PRIMARY KEY NOT NULL,
                        NAME   TEXT NOT NULL,
                        SEQ    TEXT NOT NULL,
                        LENGTH INT  NOT NULL,
                        START  INT  NOT NULL,
                        END    INT  NOT NULL,
                        STRAND TEXT NOT NULL
                    );'''
                )
                rows = [
                    (i, str(orf.name), str(orf.seq), len(orf), int(orf.start), int(orf.end), str(orf.strand))
                    for i, orf in enumerate(orfs, start=1)
                ]
                conn.executemany(
                    "INSERT INTO ORFOME(ID, NAME, SEQ, LENGTH, START, END, STRAND) VALUES (?, ?, ?, ?, ?, ?, ?);",
                    rows,
                )
        finally:
            conn.close()

    def retrieve(self):
        conn = self.__connect()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM ORFOME ORDER BY ID;")
            rows = cursor.fetchall()
            return rows
        finally:
            conn.close()

# seq = "ATGAGATGCGGC"
# tr = translate(seq)
# print(tr)

# genome_database = DatabaseGenerator(name="genome", db_type='sql')
