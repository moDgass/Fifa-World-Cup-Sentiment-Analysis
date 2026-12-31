import unittest
from matchday import aggregate, render, tag, ALIASES
from sentiment import unique


class AlwaysPositive:
    def predict(self,texts):
        return [2]*len(texts)


class TestAnalysis(unittest.TestCase):
    def test_order_offsets_dedup_ambiguous_and_reposts(self):
        data=[{"created_at":"2022-01-01T12:19:00+01:00","text":"France @ali"},
              {"created_at":"2022-01-01T11:03:00Z","text":"France @sam"},
              {"created_at":"2022-01-01T11:11:00Z","text":"RT @sam France"},
              {"created_at":"2022-01-01T11:12:00Z","text":"France faces Argentina"}]
        result=aggregate(data,AlwaysPositive())
        self.assertEqual(result["audit"]["scored"],2)
        self.assertEqual(result["windows"][0]["utc"],"2022-01-01T11:00:00+00:00")
        self.assertEqual(result["windows"][1]["team"],"Multiple teams")
        self.assertNotIn("sam",render(result))

    def test_time_and_empty(self):
        self.assertEqual(aggregate([],AlwaysPositive())["windows"],[])
        with self.assertRaises(ValueError):
            aggregate([dict(created_at="2021-01-01",text="abc")],AlwaysPositive())

    def test_alias_boundaries(self):
        self.assertEqual(tag("portugal #brasil",ALIASES),{"Portugal","Brazil"})
        self.assertFalse(tag("francesca",ALIASES))

    def test_split_deduplication(self):
        seen=set()
        unique(["Goal! @a"],[2],seen)
        texts,_=unique(["goal! @b","News"],[0,1],seen)
        self.assertEqual(texts,["news"])

    def test_change_requires_adjacent_windows_and_enough_volume(self):
        from matchday import swings
        def row(minute, team, n, up):
            return dict(utc=f"2026-06-01T00:{minute:02d}:00+00:00",team=team,n=n,positive=up,negative=n-up)
        data=[row(0, "France", 6, 1), row(10, "France", 6, 5), row(30,"France",6,0),
              row(40,"France",1,1), row(0,"Multiple teams",8,8), row(10,"Multiple teams",8,0)]
        result=swings(data[::-1],10,5)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["change"],1.3333)
        self.assertEqual(swings(data,10,7),[])

    def test_invalid_aliases_and_threshold(self):
        for bad in ({"X":"France"}, {"X":[""]}, {"Unassigned":["X"]}):
            with self.assertRaises(ValueError):
                aggregate([],AlwaysPositive(),aliases=bad)
        with self.assertRaises(ValueError):
            aggregate([],AlwaysPositive(),minimum=0)
