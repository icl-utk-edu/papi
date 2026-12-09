/*
 * Check that PAPI_read keeps the EventSet usable, that PAPI_reset starts a
 * new measurement interval, and that PAPI_start after PAPI_stop does too.
 *
 * Two phases with different profiles are used: a compute loop (mostly
 * Retiring) and a random pointer chase over a buffer larger than the LLC
 * (mostly Backend Bound).
 *
 * References, each from a new EventSet:
 *   start, chase, stop                      -> chase reference
 *   start, compute, stop                    -> compute reference
 * Then, on the EventSet that measured the compute reference:
 *   start, chase, read                      -> chase after restart
 *   reset, compute, read, stop              -> compute after reset
 *
 * If restart and reset start new intervals, each reading matches its
 * reference. If they do not, it is a mix of both phases and lands near
 * their average.
 */

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "papi.h"
#include "papi_test.h"

#define CHASE_ENTRIES (1UL << 25) /* 256 MiB of size_t */
#define CHASE_STEPS   (1UL << 22)

#define NUM_EVENTS 2

static const char *names[NUM_EVENTS] = {
	"topdown:::TOPDOWN_RETIRING_PERC",
	"topdown:::TOPDOWN_BE_BOUND_PERC",
};

static size_t *chain;
static long long chase_usec;
volatile size_t sink;

static void __attribute__((optimize("O0"))) fib(long n)
{
	long i;
	unsigned long a = 0, b = 1;
	for (i = 0; i < n; i++)
	{
		b = b + a;
		a = b - a;
	}
	sink = (size_t)a;
}

static void build_chain(void)
{
	size_t i, j, tmp;

	chain = malloc(CHASE_ENTRIES * sizeof(*chain));
	if (chain == NULL)
		test_skip(__FILE__, __LINE__, "Not enough memory for the pointer chase", 0);

	/* Sattolo's algorithm: one random cycle through every entry */
	for (i = 0; i < CHASE_ENTRIES; i++)
		chain[i] = i;
	srand(1);
	for (i = CHASE_ENTRIES - 1; i > 0; i--)
	{
		j = (((size_t)rand() << 16) ^ (size_t)rand()) % i;
		tmp = chain[i];
		chain[i] = chain[j];
		chain[j] = tmp;
	}
}

static void chase(void)
{
	size_t i, p = 0;
	long long t0 = PAPI_get_real_usec();
	for (i = 0; i < CHASE_STEPS; i++)
		p = chain[p];
	sink = p;
	chase_usec = PAPI_get_real_usec() - t0;
}

/* Run the compute loop for about as long as the chase took */
static void compute(void)
{
	long long t0 = PAPI_get_real_usec();
	do
		fib(100000);
	while (PAPI_get_real_usec() - t0 < chase_usec);
}

static void to_perc(const long long *raw, double *out)
{
	int i;
	for (i = 0; i < NUM_EVENTS; i++)
		memcpy(&out[i], &raw[i], sizeof(double));
}

static void check(int ret, const char *what)
{
	if (ret != PAPI_OK)
		test_fail(__FILE__, __LINE__, what, ret);
}

static int new_eventset(void)
{
	int i, ret, es = PAPI_NULL;

	check(PAPI_create_eventset(&es), "PAPI_create_eventset");
	for (i = 0; i < NUM_EVENTS; i++)
	{
		ret = PAPI_add_named_event(es, names[i]);
		if (ret != PAPI_OK)
			test_skip(__FILE__, __LINE__, names[i], ret);
	}
	return es;
}

static void free_eventset(int *es)
{
	check(PAPI_cleanup_eventset(*es), "PAPI_cleanup_eventset");
	check(PAPI_destroy_eventset(es), "PAPI_destroy_eventset");
}

static int count_perf_event_fds(void)
{
	DIR *fds = opendir("/proc/self/fd");
	struct dirent *entry;
	int count = 0;
	char target[sizeof("anon_inode:[perf_event]")];

	if (fds == NULL)
		test_skip(__FILE__, __LINE__, "Cannot inspect /proc/self/fd", 0);

	while ((entry = readdir(fds)) != NULL)
	{
		ssize_t length = readlinkat(dirfd(fds), entry->d_name, target, sizeof(target));
		if (length == (ssize_t)(sizeof(target) - 1) &&
		    memcmp(target, "anon_inode:[perf_event]", length) == 0)
			count++;
	}

	closedir(fds);
	return count;
}

/* Check the descriptor lifetime before interpreting any sampled values. */
static void check_descriptor_lifetime(void)
{
	int initial = count_perf_event_fds();
	int es = new_eventset();
	long long raw[NUM_EVENTS];

	check(PAPI_start(es), "PAPI_start");
	int active = count_perf_event_fds();
	if (active != initial + 2)
		test_fail(__FILE__, __LINE__, "TopDown did not open SLOTS and PERF_METRICS", 0);
	check(PAPI_read(es, raw), "PAPI_read");
	if (count_perf_event_fds() != active)
		test_fail(__FILE__, __LINE__, "PAPI_read closed TopDown descriptors", 0);
	check(PAPI_stop(es, raw), "PAPI_stop");
	if (count_perf_event_fds() != active)
		test_fail(__FILE__, __LINE__, "PAPI_stop closed TopDown descriptors", 0);
	free_eventset(&es);
	if (count_perf_event_fds() != initial)
		test_fail(__FILE__, __LINE__, "EventSet cleanup leaked TopDown descriptors", 0);
}

/* Fail if the reading is not closer to its reference than to the average
 * of both phases. */
static void expect(const double *got, const double *ref, const double *other,
		   const char *msg)
{
	int i;
	double mix, to_ref, to_mix;

	for (i = 0; i < NUM_EVENTS; i++)
	{
		mix = (ref[i] + other[i]) / 2.0;
		to_ref = got[i] > ref[i] ? got[i] - ref[i] : ref[i] - got[i];
		to_mix = got[i] > mix ? got[i] - mix : mix - got[i];
		if (to_ref >= to_mix)
			test_fail(__FILE__, __LINE__, msg, 0);
	}
}

int main(int argc, char **argv)
{
	int quiet, es;
	long long raw[NUM_EVENTS];
	double chase_ref[NUM_EVENTS], comp_ref[NUM_EVENTS];
	double chase_restart[NUM_EVENTS], comp_reset[NUM_EVENTS];

	quiet = tests_quiet(argc, argv);

	if (PAPI_library_init(PAPI_VER_CURRENT) != PAPI_VER_CURRENT)
		test_fail(__FILE__, __LINE__, "PAPI_library_init", 0);

	check_descriptor_lifetime();
	build_chain();

	es = new_eventset();
	check(PAPI_start(es), "PAPI_start");
	chase();
	check(PAPI_stop(es, raw), "PAPI_stop");
	to_perc(raw, chase_ref);
	free_eventset(&es);

	es = new_eventset();
	check(PAPI_start(es), "PAPI_start");
	compute();
	check(PAPI_stop(es, raw), "PAPI_stop");
	to_perc(raw, comp_ref);

	check(PAPI_start(es), "PAPI_start after PAPI_stop");
	chase();
	check(PAPI_read(es, raw), "PAPI_read");
	to_perc(raw, chase_restart);

	check(PAPI_reset(es), "PAPI_reset");
	compute();
	check(PAPI_read(es, raw), "PAPI_read after PAPI_reset");
	to_perc(raw, comp_reset);
	check(PAPI_stop(es, raw), "PAPI_stop");
	free_eventset(&es);

	if (!quiet)
	{
		printf("                        Retiring  BE Bound\n");
		printf("chase reference         %6.1lf%%   %6.1lf%%\n", chase_ref[0], chase_ref[1]);
		printf("compute reference       %6.1lf%%   %6.1lf%%\n", comp_ref[0], comp_ref[1]);
		printf("chase after restart     %6.1lf%%   %6.1lf%%\n", chase_restart[0], chase_restart[1]);
		printf("compute after reset     %6.1lf%%   %6.1lf%%\n", comp_reset[0], comp_reset[1]);
	}

	if (comp_ref[0] - chase_ref[0] < 10.0)
	{
		free(chain);
		test_skip(__FILE__, __LINE__,
			"Compute and chase phases are too similar to check restart and reset", 0);
	}

	expect(chase_restart, chase_ref, comp_ref,
		"PAPI_start after PAPI_stop did not start a new measurement interval");
	expect(comp_reset, comp_ref, chase_ref,
		"PAPI_reset did not start a new measurement interval");

	free(chain);
	test_pass(__FILE__);
	return 0;
}
