# Makefile: Defines build targets to compile the library and tests
#
# Copyright (C) 2026  Jacob Rains
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
LIBNAME := sparsec
TEST_SRC := test.c
INSTALL_PREFIX ?= /usr/local/

# Compiler definitions
CC := gcc
CFLAGS := -O3 -Wall -Wextra
AR := ar
ARFLAGS := -rcs

# Valgrind test flags
VALGRIND_FLAGS := -s --leak-check=full --show-leak-kinds=all --track-origins=yes

# External libraries used
EXT_LIBS := m

# File extensions
SRC_EXT := .c
INC_EXT := .h
LIB_EXT := .a
OBJ_EXT := .o

# Directories
SRC_DIR := src
INC_DIR := inc
LIB_DIR := lib
OBJ_DIR := obj
BIN_DIR := bin
TEST_DIR := test

# File globs
SRCS := $(wildcard $(SRC_DIR)/*$(SRC_EXT))
INCS := $(wildcard $(INC_DIR)/*$(INC_EXT))
OBJS := $(SRCS:$(SRC_DIR)/%$(SRC_EXT)=$(OBJ_DIR)/%$(OBJ_EXT))

# Install file basenames
LIB_FILE := lib$(LIBNAME)$(LIB_EXT)
INC_FILES := $(INCS:$(INC_DIR)/%=%)

# Library target
LIB := $(LIB_DIR)/$(LIB_FILE)

# Test target
TEST := $(BIN_DIR)/test

# Default target
build: build-lib build-test
.PHONY: build

# Build all and make compile_commands
all: compile_commands.json
.PHONY: all

# Install library
install: $(LIB)
	cp $(INCS) $(INSTALL_PREFIX)/include
	cp $(LIB) $(INSTALL_PREFIX)/lib/$(LIB_FILE)
.PHONY: install

# Uninstall library
uninstall:
	rm -f $(addprefix $(INSTALL_PREFIX)/include/,$(INC_FILES))
	rm -f $(INSTALL_PREFIX)/lib/$(LIB_FILE)
.PHONY: uninstall

# Executable target
build-test: $(TEST)
.PHONY: build-test

# Library target
build-lib: $(LIB)
.PHONY: build-lib

# Run test target
test: $(TEST)
	./$(TEST)
.PHONY: test

# Clean target
clean:
	rm -f $(wildcard $(OBJ_DIR)/*$(OBJ_EXT))
	rm -f $(wildcard $(LIB_DIR)/*$(LIB_EXT))
	rm -f $(TEST)
	rm -f compile_commands.json
.PHONY: clean

re: clean all
.PHONY: re

re-test: clean test
.PHONY: re-test

valgrind: $(TEST)
	valgrind $(VALGRIND_FLAGS) ./$(TEST)

# Format sources
format:
	@for source in $(SRCS) $(INCS); \
	do \
		clang-format -i $$source; \
	done
.PHONY: format

compile_commands.json compile_commands:
	@make clean
	bear -- make

dmsg:
	$(info $(INCS:$(INC_DIR)/%=%))
.PHONY: dmsg

# Build executable linking library
$(TEST): $(TEST_DIR)/test.c $(wildcard $(TEST_DIR)/*.c) $(wildcard $(TEST_DIR)/*.h) $(LIB) $(INCS)
	$(CC) $(CFLAGS) $< -o $@ -Wno-unused-function -I$(INC_DIR) -L$(LIB_DIR) -l$(LIBNAME) $(addprefix -l,$(EXT_LIBS))

# Build library from object files
$(LIB): $(OBJS)
	$(AR) $(ARFLAGS) $@ $(OBJS)

# Compile sources into object files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(INCS)
	$(CC) $(CFLAGS) -static -c $< -o $@ -I$(INC_DIR) $(addprefix -l,$(EXT_LIBS))
