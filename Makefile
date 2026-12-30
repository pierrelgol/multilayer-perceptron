NAME := mlp
ZIG_VERSION := 0.17.1
SOURCES := $(shell find src -type f) build.zig build.zig.zon

ifeq ($(shell zig version 2>/dev/null),$(ZIG_VERSION))
ZIG := zig
else
ZIG := .zig-toolchain/zig
endif

PLATFORM := $(subst arm64,aarch64,$(shell uname -m))-$(subst darwin,macos,$(shell uname -s | tr A-Z a-z))
ARCHIVE := https://ziglang.org/download/$(ZIG_VERSION)/zig-$(PLATFORM)-$(ZIG_VERSION).tar.xz

all: $(NAME)

$(NAME): $(SOURCES) | $(filter .zig-toolchain/zig,$(ZIG))
	$(ZIG) build -Doptimize=safe
	cp zig-out/bin/$(NAME) $(NAME)

.zig-toolchain/zig:
	mkdir -p $(@D)
	curl -fL $(ARCHIVE) | tar -xJ -C $(@D) --strip-components 1

test: | $(filter .zig-toolchain/zig,$(ZIG))
	$(ZIG) build test --summary all

clean:
	rm -rf .zig-cache

fclean: clean
	rm -rf zig-out zig-pkg .zig-toolchain $(NAME)

re: fclean all

.DELETE_ON_ERROR:
.NOTPARALLEL:
.PHONY: all test clean fclean re
