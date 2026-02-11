from django.shortcuts import render
from .models import FeedbackSentiment
from django.db.models import Count, Avg
from django.http import JsonResponse

def feedback_json(request):
    data = list(FeedbackSentiment.objects.values())
    return JsonResponse(data, safe=False)

def get_reason(counts, score):
    total = sum(counts.values())
    if total == 0:
        return ("No feedback", "ℹ️ Not enough data.")
    
    dominant = max(counts, key=counts.get)
    percent = counts[dominant] / total

    if dominant == "negative" and (percent > 0.5 or score < -0.2):
        return ("High negative sentiment and low score.", "⚠️ Group needs improvement.")
    elif dominant == "positive" and (percent > 0.5 and score > 0.4):
        return ("Positive sentiment dominates with high score.", "✅ Excellent teamwork.")
    else:
        return ("Mixed sentiment distribution.", "ℹ️ Observe this group more.")

def sentiment_dashboard(request, course_name=None):
    all_data = FeedbackSentiment.objects.all()
    course_names = sorted(all_data.values_list("course_name", flat=True).distinct())

    if course_name:
        filtered_data = all_data.filter(course_name=course_name)
    else:
        filtered_data = all_data

    chart_courses = [course_name] if course_name else course_names
    sentiments = filtered_data.values("course_name", "sentiment").annotate(count=Count("sentiment"))

    def get_counts(sentiment_label):
        return [
            next((x["count"] for x in sentiments if x["course_name"] == course and x["sentiment"] == sentiment_label), 0)
            for course in chart_courses
        ]

    context = {
        "course_names": course_names,
        "selected_course": course_name,
        "positive_counts": get_counts("positive"),
        "neutral_counts": get_counts("neutral"),
        "negative_counts": get_counts("negative"),
        "chart_courses": chart_courses,
    }

    pie_data = filtered_data.values("sentiment").annotate(count=Count("sentiment"))
    context["pie_labels"] = [x["sentiment"] for x in pie_data]
    context["pie_values"] = [x["count"] for x in pie_data]

    group_sentiments = filtered_data.values("group_id", "group_name", "course_name", "sentiment").annotate(count=Count("sentiment"))
    compound_scores = filtered_data.values("group_id", "course_name").annotate(avg_score=Avg("compound_score"))

    insight_dict = {}
    for item in group_sentiments:
        key = (item["group_name"], item["course_name"])
        if key not in insight_dict:
            insight_dict[key] = {"positive": 0, "neutral": 0, "negative": 0}
        insight_dict[key][item["sentiment"]] = item["count"]

    score_map = {(item["group_id"], item["course_name"]): item["avg_score"] for item in compound_scores}

    insights = []
    for (group, course), counts in insight_dict.items():
        avg_compound = score_map.get((item["group_id"], course), 0)
        reason, message = get_reason(counts, avg_compound)

        insights.append({
            "group": group,
            "course": course,
            "positive": counts["positive"],
            "neutral": counts["neutral"],
            "negative": counts["negative"],
            "recommendation": message,
            "reason": reason,
            "avg_score": round(avg_compound, 2) if avg_compound else 0
        })

    context["insights"] = insights
    return render(request, "sentiment/sentiment_dashboard.html", context)

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from django.shortcuts import redirect
from .models import FeedbackSentiment

def reanalyze_sentiment(request):
    analyzer = SentimentIntensityAnalyzer()
    feedbacks = FeedbackSentiment.objects.all()
    
    for obj in feedbacks:
        score = analyzer.polarity_scores(obj.feedback_text)['compound']
        obj.compound_score = score
        obj.sentiment = (
            'positive' if score > 0.05 else
            'negative' if score < -0.05 else
            'neutral'
        )
        obj.save()
    
    return redirect('/sentiment/dashboard/')
